#!/usr/bin/env python3
"""Run additional Ascend C API-level vector/reduce benchmarks on 910B3."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


CASES = [
    ("ln_fp16", 101, "fp16", 16384, 1),
    ("leaky_relu_fp16", 102, "fp16", 16384, 1),
    ("compare_gt_fp16", 106, "fp16", 16384, 1),
    ("compare_scalar_eq_fp16", 107, "fp16", 16384, 1),
    ("select_fp16", 108, "fp16", 16384, 1),
    ("brcb_fp16", 109, "fp16", 4096, 8),
    ("block_reduce_sum_fp16", 110, "fp16", 1024, 8),
    ("block_reduce_max_fp16", 111, "fp16", 1024, 8),
    ("block_reduce_min_fp16", 112, "fp16", 1024, 8),
    ("whole_reduce_sum_fp16", 113, "fp16", 1024, 8),
    ("whole_reduce_max_fp16", 114, "fp16", 1024, 8),
    ("whole_reduce_min_fp16", 115, "fp16", 1024, 8),
    ("reduce_sum_fp16", 116, "fp16", 1024, 1),
    ("reduce_max_fp16", 117, "fp16", 1024, 1),
    ("reduce_min_fp16", 118, "fp16", 1024, 1),
    ("ln_fp32", 101, "fp32", 8192, 1),
    ("leaky_relu_fp32", 102, "fp32", 8192, 1),
    ("compare_gt_fp32", 106, "fp32", 8192, 1),
    ("select_fp32", 108, "fp32", 8192, 1),
    ("brcb_fp32", 109, "fp32", 2048, 8),
    ("block_reduce_sum_fp32", 110, "fp32", 512, 8),
    ("block_reduce_max_fp32", 111, "fp32", 512, 8),
    ("block_reduce_min_fp32", 112, "fp32", 512, 8),
    ("whole_reduce_sum_fp32", 113, "fp32", 512, 8),
    ("whole_reduce_max_fp32", 114, "fp32", 512, 8),
    ("whole_reduce_min_fp32", 115, "fp32", 512, 8),
    ("reduce_sum_fp32", 116, "fp32", 512, 1),
    ("reduce_max_fp32", 117, "fp32", 512, 1),
    ("reduce_min_fp32", 118, "fp32", 512, 1),
    ("cast_f16_f32", 103, "mixed", 8192, 1),
    ("cast_f32_f16", 104, "mixed", 8192, 1),
    ("cast_f32_f32_floor", 105, "mixed", 8192, 1),
]


def mad_clean(values: list[float]) -> list[float]:
    valid = [v for v in values if v >= 1.0]
    if len(valid) < 5:
        return valid or values
    median = statistics.median(valid)
    mad = statistics.median([abs(v - median) for v in valid])
    if mad == 0:
        return valid
    threshold = 3.0 * 1.4826 * mad
    return [v for v in valid if abs(v - median) <= threshold]


def time_case(fn, stream, pool, reps: int, api_id: int, count: int, dtype_code: int,
              repeat_time: int, cores: int) -> dict:
    def one(run_reps: int) -> None:
        fn(cores, stream, ctypes.c_void_p(pool.data_ptr()), run_reps, api_id, count, dtype_code, repeat_time)

    for _ in range(10):
        one(reps)
    torch.npu.synchronize()

    raw = []
    for _ in range(30):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        one(reps)
        end.record()
        torch.npu.synchronize()
        raw.append(start.elapsed_time(end) * 1000.0)
    clean = mad_clean(raw)
    med = statistics.median(clean)

    raw4 = []
    for _ in range(10):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        one(reps * 4)
        end.record()
        torch.npu.synchronize()
        raw4.append(start.elapsed_time(end) * 1000.0)
    clean4 = mad_clean(raw4)
    med4 = statistics.median(clean4)
    scale = med4 / med if med > 0 else 0.0
    return {
        "median_us": med,
        "min_us": min(clean),
        "max_us": max(clean),
        "mean_us": statistics.mean(clean),
        "stddev_us": statistics.pstdev(clean),
        "median_us_4x": med4,
        "scale_ratio": scale,
        "scale_ok": 3.0 <= scale <= 6.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", default=str(Path(__file__).resolve().parent / "build" / "extended_vec_api.so"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "extended_vec_api_results.jsonl"))
    parser.add_argument("--reps", type=int, default=200000)
    parser.add_argument("--cores", type=int, default=20)
    parser.add_argument("--device", type=int, default=int(os.environ.get("NPU_DEV", "0")))
    args = parser.parse_args()

    torch.npu.set_device(args.device)
    lib = ctypes.CDLL(args.so)
    fn = lib.call_kernel
    fn.argtypes = [
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
    ]
    fn.restype = None
    stream = torch.npu.current_stream()._as_parameter_

    max_count = max(case[3] for case in CASES)
    pool_elems = args.cores * max_count * 16
    pool = torch.ones(pool_elems, device="npu", dtype=torch.float16)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for name, api_id, dtype, count, repeat_time in CASES:
            dtype_code = 32 if dtype == "fp32" else 16
            record = {
                "case": name,
                "api": name.rsplit("_fp", 1)[0] if "_fp" in name else name,
                "dtype": dtype,
                "count": count,
                "repeat_time": repeat_time,
                "reps": args.reps,
                "cores": args.cores,
                "device": args.device,
            }
            try:
                record.update(time_case(fn, stream, pool, args.reps, api_id, count, dtype_code,
                                        repeat_time, args.cores))
                record["status"] = "pass"
            except Exception as error:  # noqa: BLE001
                record["status"] = "fail"
                record["error"] = repr(error)
            print(json.dumps(record, sort_keys=True), flush=True)
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
