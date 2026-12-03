#!/usr/bin/env python3
"""Predict the same basic Ascend C API cases with tilesim."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType

import core.backend.tile_op_costmodel.ascend_c_api  # noqa: F401


OPCODES = {
    "add": TileOpCode.ADD,
    "sub": TileOpCode.SUB,
    "mul": TileOpCode.MUL,
    "div": TileOpCode.DIV,
    "max": TileOpCode.MAX,
    "min": TileOpCode.MIN,
    "abs": TileOpCode.ABS,
    "exp": TileOpCode.EXP,
    "sqrt": TileOpCode.SQRT,
    "adds": TileOpCode.ADDS,
    "muls": TileOpCode.MULS,
    "duplicate": TileOpCode.DUPLICATE,
}

DTYPES = {
    "fp16": DType.FP16,
    "fp32": DType.FP32,
}


def tensor(name: str, dtype: DType, count: int) -> TileEntity:
    return TileEntity(name, dtype, MemLoc.UB, [count])


def predict_case(case: dict, clock_ghz: float) -> dict:
    api = case["api"]
    dtype = DTYPES[case["dtype"]]
    count = int(case["count"])
    ctx = TileOpContext(load_arc_config("910B3"), int(case.get("cores", 20)), False, False)
    src0 = tensor("src0", dtype, count)
    src1 = tensor("src1", dtype, count)
    dst = tensor("dst", dtype, count)

    if api in {"add", "sub", "mul", "div", "max", "min"}:
        inputs = [src0, src1]
        outputs = [dst]
        attrs = {"count": count}
    elif api in {"abs", "exp", "sqrt", "adds", "muls"}:
        inputs = [src0]
        outputs = [dst]
        attrs = {"count": count, "scalar": 1.25}
    elif api == "duplicate":
        inputs = []
        outputs = [dst]
        attrs = {"count": count, "scalar": 1.25}
    else:
        raise ValueError(f"unsupported api case: {api}")

    op = TileOpEntity(case["case"], OPCODES[api], inputs, outputs, ctx, attrs=attrs)
    pred = tile_op_dispatch(op, TileOpType.ASCEND_C_API, version=1)
    measured_cycles = float(case["median_us"]) * clock_ghz * 1000.0 / float(case["reps"])
    pred_cycles = float(pred.cycles)
    ape = abs(pred_cycles - measured_cycles) / measured_cycles * 100.0 if measured_cycles else None
    return {
        **case,
        "measured_cycles_per_api": measured_cycles,
        "pred_cycles_per_api": pred_cycles,
        "abs_err_cycles": pred_cycles - measured_cycles,
        "ape_pct": ape,
        "tilesim_cce": [item.inst.value for item in pred.cce_list],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "basic_vec_api_results.jsonl"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "basic_vec_api_compare.jsonl"))
    parser.add_argument("--clock-ghz", type=float, default=1.8)
    args = parser.parse_args()

    records = []
    for line in Path(args.input).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        case = json.loads(line)
        if case.get("status") != "pass":
            records.append({**case, "compare_status": "skip"})
            continue
        try:
            records.append({**predict_case(case, args.clock_ghz), "compare_status": "pass"})
        except Exception as error:  # noqa: BLE001
            records.append({**case, "compare_status": "fail", "predict_error": repr(error)})

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    for record in records:
        print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
