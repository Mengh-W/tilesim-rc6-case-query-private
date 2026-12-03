#!/usr/bin/env python3
"""Predict extended Ascend C API benchmark cases with tilesim."""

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


def tensor(name: str, dtype: DType, count: int) -> TileEntity:
    return TileEntity(name, dtype, MemLoc.UB, [count])


def make_op(case: dict) -> TileOpEntity:
    api = case["api"]
    dtype = DTYPES.get(case["dtype"], DType.FP32)
    count = int(case["count"])
    repeat_time = int(case.get("repeat_time", 1))
    ctx = TileOpContext(load_arc_config("910B3"), int(case.get("cores", 20)), False, False)

    src0 = tensor("src0", dtype, count)
    src1 = tensor("src1", dtype, count)
    dst = tensor("dst", dtype, count)

    if api in {"ln", "leaky_relu"}:
        opcode = TileOpCode.LN if api == "ln" else TileOpCode.LEAKY_RELU
        return TileOpEntity(case["case"], opcode, [src0], [dst], ctx,
                            attrs={"count": count, "scalar": 0.125})
    if api == "compare_gt":
        # Current tilesim Compare model expects the compute dtype from output.
        return TileOpEntity(case["case"], TileOpCode.COMPARE, [src0, src1], [dst], ctx,
                            attrs={"count": count, "compare_mode": "GT"})
    if api == "compare_scalar_eq":
        return TileOpEntity(case["case"], TileOpCode.COMPARE_SCALAR, [src0], [dst], ctx,
                            attrs={"count": count, "compare_mode": "EQ", "scalar": 0})
    if api == "select":
        return TileOpEntity(case["case"], TileOpCode.SELECT, [src0, src1], [dst], ctx,
                            attrs={"count": count, "sel_mode": "VSEL_TENSOR_TENSOR_MODE"})
    if api == "brcb":
        return TileOpEntity(case["case"], TileOpCode.BRCB, [src0], [dst], ctx,
                            attrs={"repeat_time": repeat_time})
    reduce_fixed = {
        "block_reduce_sum": TileOpCode.BLOCK_REDUCE_SUM,
        "block_reduce_max": TileOpCode.BLOCK_REDUCE_MAX,
        "block_reduce_min": TileOpCode.BLOCK_REDUCE_MIN,
        "whole_reduce_sum": TileOpCode.WHOLE_REDUCE_SUM,
        "whole_reduce_max": TileOpCode.WHOLE_REDUCE_MAX,
        "whole_reduce_min": TileOpCode.WHOLE_REDUCE_MIN,
    }
    if api in reduce_fixed:
        return TileOpEntity(case["case"], reduce_fixed[api], [src0], [dst], ctx,
                            attrs={"repeat_time": repeat_time})
    reduce_count = {
        "reduce_sum": TileOpCode.REDUCE_SUM,
        "reduce_max": TileOpCode.REDUCE_MAX,
        "reduce_min": TileOpCode.REDUCE_MIN,
    }
    if api in reduce_count:
        return TileOpEntity(case["case"], reduce_count[api], [src0], [dst], ctx,
                            attrs={"overload": "count", "count": count})
    if api == "cast_f16_f32":
        return TileOpEntity(case["case"], TileOpCode.CAST, [tensor("src0", DType.FP16, count)],
                            [tensor("dst", DType.FP32, count)], ctx,
                            attrs={"count": count, "round_mode": "CAST_NONE"})
    if api == "cast_f32_f16":
        return TileOpEntity(case["case"], TileOpCode.CAST, [tensor("src0", DType.FP32, count)],
                            [tensor("dst", DType.FP16, count)], ctx,
                            attrs={"count": count, "round_mode": "CAST_NONE"})
    if api == "cast_f32_f32_floor":
        return TileOpEntity(case["case"], TileOpCode.CAST, [tensor("src0", DType.FP32, count)],
                            [tensor("dst", DType.FP32, count)], ctx,
                            attrs={"count": count, "round_mode": "CAST_FLOOR"})
    raise ValueError(f"unsupported api case: {api}")


def predict_case(case: dict, clock_ghz: float) -> dict:
    op = make_op(case)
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
    parser.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "extended_vec_api_results.jsonl"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "extended_vec_api_compare.jsonl"))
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
