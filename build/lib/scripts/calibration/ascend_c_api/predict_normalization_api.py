#!/usr/bin/env python3
"""Predict normalization Ascend C API benchmark cases with tilesim."""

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


DTYPES = {"fp16": DType.FP16, "fp32": DType.FP32}


def tensor(name: str, dtype: DType, shape: list[int]) -> TileEntity:
    return TileEntity(name, dtype, MemLoc.UB, shape)


def make_op(case: dict) -> TileOpEntity:
    dtype = DTYPES[case["dtype"]]
    a_len = int(case["a_length"])
    r_len = int(case["r_length"])
    rwp = int(case["r_length_with_padding"])
    ctx = TileOpContext(load_arc_config("910B3"), int(case.get("cores", 20)), False, False)
    src = tensor("src", dtype, [a_len, rwp])
    gamma = tensor("gamma", dtype, [rwp])
    beta = tensor("beta", dtype, [rwp])
    mean = tensor("mean", DType.FP32, [a_len])
    variance = tensor("variance", DType.FP32, [a_len])
    output = tensor("output", dtype, [a_len, rwp])
    rstd = tensor("rstd", DType.FP32, [a_len])
    workspace = tensor("workspace", DType.UINT8, [(a_len + 8 * a_len * rwp + 1024) * 4])
    attrs = {
        "epsilon": 1e-5,
        "a_length": a_len,
        "r_length": r_len,
        "r_length_with_padding": rwp,
        "loop_round": 1,
    }
    if case["api"] == "normalize":
        return TileOpEntity(
            case["case"], TileOpCode.NORMALIZE,
            [mean, variance, src, gamma, beta, workspace],
            [output, rstd], ctx, attrs=attrs,
        )
    if case["api"] == "layer_norm":
        return TileOpEntity(
            case["case"], TileOpCode.LAYER_NORM,
            [src, gamma, beta, workspace],
            [output, mean, rstd], ctx, attrs=attrs,
        )
    raise ValueError(f"unsupported api case: {case['api']}")


def predict_case(case: dict, clock_ghz: float) -> dict:
    pred = tile_op_dispatch(make_op(case), TileOpType.ASCEND_C_API, version=1)
    measured_cycles = float(case["median_us"]) * clock_ghz * 1000.0 / float(case["reps"])
    pred_cycles = float(pred.cycles)
    return {
        **case,
        "measured_cycles_per_api": measured_cycles,
        "pred_cycles_per_api": pred_cycles,
        "abs_err_cycles": pred_cycles - measured_cycles,
        "ape_pct": abs(pred_cycles - measured_cycles) / measured_cycles * 100.0 if measured_cycles else None,
        "tilesim_cce": [item.inst.value for item in pred.cce_list],
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "normalization_api_results.jsonl"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "normalization_api_compare.jsonl"))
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
