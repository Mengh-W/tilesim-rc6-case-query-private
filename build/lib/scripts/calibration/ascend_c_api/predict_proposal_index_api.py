#!/usr/bin/env python3
"""Predict proposal/index Ascend C API benchmark cases with tilesim."""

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


DTYPES = {"fp16": DType.FP16, "fp32": DType.FP32, "int32": DType.INT32}


def tensor(name: str, dtype: DType, count: int) -> TileEntity:
    return TileEntity(name, dtype, MemLoc.UB, [count])


def make_op(case: dict) -> TileOpEntity:
    api = case["api"]
    dtype = DTYPES[case["dtype"]]
    count = int(case["count"])
    repeat = int(case.get("repeat_time", 1))
    ctx = TileOpContext(load_arc_config("910B3"), int(case.get("cores", 20)), False, False)

    src0 = tensor("src0", dtype, count * 8)
    src1 = tensor("src1", dtype, count * 8)
    src2 = tensor("src2", dtype, count * 8)
    src3 = tensor("src3", dtype, count * 8)
    dst = tensor("dst", dtype, count * 8)
    index = tensor("index", DType.INT32, count * 2)
    mask = tensor("mask", DType.UINT8, count)
    tmp = tensor("tmp", DType.UINT8, count * dtype.size * 8 + 4096)

    if api == "arith_progression":
        return TileOpEntity(case["case"], TileOpCode.ARITH_PROGRESSION, [], [tensor("dst", dtype, count)], ctx,
                            attrs={"first_term": 0, "common_diff": 1, "count": count})
    if api == "sort32":
        return TileOpEntity(case["case"], TileOpCode.SORT32, [src0, index], [dst], ctx,
                            attrs={"repeat_time": repeat})
    if api == "sort":
        return TileOpEntity(case["case"], TileOpCode.SORT, [src0, index, tmp], [dst, index], ctx,
                            attrs={"cal_count": count})
    if api == "mrgsort":
        return TileOpEntity(
            case["case"], TileOpCode.MRGSORT, [src0, src1, src2, src3], [dst], ctx,
            attrs={
                "element_lengths": [count, count, count, count],
                "valid_bit": 0b1111,
                "repeat_time": repeat,
                "if_exhausted_suspension": False,
            },
        )
    if api == "extract":
        return TileOpEntity(case["case"], TileOpCode.EXTRACT, [src0], [dst, index], ctx,
                            attrs={"repeat_time": repeat})
    if api == "gather_mask":
        return TileOpEntity(case["case"], TileOpCode.GATHER_MASK, [src0], [dst], ctx,
                            attrs={
                                "src1_pattern": 1,
                                "reduce_mode": False,
                                "mask": 0,
                                "repeat_time": repeat,
                                "src0_block_stride": 1,
                                "src0_repeat_stride": 8,
                                "src1_repeat_stride": 0,
                            })
    if api == "select_with_bytes_mask":
        return TileOpEntity(
            case["case"], TileOpCode.SELECT_WITH_BYTES_MASK, [tensor("src0", dtype, count), mask, tmp],
            [tensor("dst", dtype, count)], ctx,
            attrs={
                "first_axis": 16,
                "src_last_axis": count // 16,
                "mask_last_axis": count // 16,
                "scalar": 1.0,
                "scalar_side": "src1",
                "is_reuse_mask": True,
                "tmp_buffer_bytes": count * dtype.size * 8 + 4096,
            },
        )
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
    parser.add_argument("--input", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "proposal_index_api_results.jsonl"))
    parser.add_argument("--output", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "proposal_index_api_compare.jsonl"))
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
