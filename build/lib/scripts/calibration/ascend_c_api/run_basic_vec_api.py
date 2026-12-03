#!/usr/bin/env python3
"""Run Ascend C API-level basic vector benchmark on 910B3."""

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
    ("add_fp16", 1, "fp16", 16384),
    ("sub_fp16", 2, "fp16", 16384),
    ("mul_fp16", 3, "fp16", 16384),
    ("div_fp16", 4, "fp16", 16384),
    ("max_fp16", 5, "fp16", 16384),
    ("min_fp16", 6, "fp16", 16384),
    ("abs_fp16", 7, "fp16", 16384),
    ("exp_fp16", 8, "fp16", 16384),
    ("sqrt_fp16", 9, "fp16", 16384),
    ("adds_fp16", 10, "fp16", 16384),
    ("muls_fp16", 11, "fp16", 16384),
    ("duplicate_fp16", 12, "fp16", 16384),
    ("add_fp32", 1, "fp32", 8192),
    ("sub_fp32", 2, "fp32", 8192),
    ("mul_fp32", 3, "fp32", 8192),
    ("div_fp32", 4, "fp32", 8192),
    ("max_fp32", 5, "fp32", 8192),
    ("min_fp32", 6, "fp32", 8192),
    ("abs_fp32", 7, "fp32", 8192),
    ("exp_fp32", 8, "fp32", 8192),
    ("sqrt_fp32", 9, "fp32", 8192),
    ("adds_fp32", 10, "fp32", 8192),
    ("muls_fp32", 11, "fp32", 8192),
    ("duplicate_fp32", 12, "fp32", 8192),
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


def time_case(fn, stream, pool, reps: int, api_id: int, count: int, dtype_code: int, cores: int) -> dict:
    def one(run_reps: int) -> None:
        fn(cores, stream, ctypes.c_void_p(pool.data_ptr()), run_reps, api_id, count, dtype_code, 0)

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
    parser.add_argument("--so", default=str(Path(__file__).resolve().parent / "build" / "basic_vec_api.so"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "basic_vec_api_results.jsonl"))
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
        ctypes.c_uint32,
    ]
    fn.restype = None
    stream = torch.npu.current_stream()._as_parameter_

    # fp16 backing is enough; fp32 cases reinterpret the same bytes and stay
    # inside the allocation because count is halved.
    max_count = max(case[3] for case in CASES)
    pool_elems = args.cores * max_count * 8
    pool = torch.ones(pool_elems, device="npu", dtype=torch.float16)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for name, api_id, dtype, count in CASES:
            dtype_code = 32 if dtype == "fp32" else 16
            record = {
                "case": name,
                "api": name.rsplit("_", 1)[0],
                "dtype": dtype,
                "count": count,
                "reps": args.reps,
                "cores": args.cores,
                "device": args.device,
            }
            try:
                record.update(time_case(fn, stream, pool, args.reps, api_id, count, dtype_code, args.cores))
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
