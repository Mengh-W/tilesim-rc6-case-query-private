#!/usr/bin/env python3
"""Run high-level Ascend C math API benchmarks on 910B3."""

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
    ("log_fp16", 201, "fp16", 4096),
    ("sigmoid_fp16", 202, "fp16", 4096),
    ("swish_fp16", 203, "fp16", 4096),
    ("tanh_fp16", 204, "fp16", 4096),
    ("power_scalar_fp16", 205, "fp16", 4096),
    ("power_tensor_fp16", 206, "fp16", 4096),
    ("log_fp32", 201, "fp32", 2048),
    ("sigmoid_fp32", 202, "fp32", 2048),
    ("swish_fp32", 203, "fp32", 2048),
    ("tanh_fp32", 204, "fp32", 2048),
    ("power_scalar_fp32", 205, "fp32", 2048),
    ("power_tensor_fp32", 206, "fp32", 2048),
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
        fn(cores, stream, ctypes.c_void_p(pool.data_ptr()), run_reps, api_id, count, dtype_code)

    for _ in range(5):
        one(reps)
    torch.npu.synchronize()

    raw = []
    for _ in range(20):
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
    for _ in range(5):
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        start.record()
        one(reps * 4)
        end.record()
        torch.npu.synchronize()
        raw4.append(start.elapsed_time(end) * 1000.0)
    med4 = statistics.median(mad_clean(raw4))
    return {
        "median_us": med,
        "min_us": min(clean),
        "max_us": max(clean),
        "mean_us": statistics.mean(clean),
        "stddev_us": statistics.pstdev(clean),
        "median_us_4x": med4,
        "scale_ratio": med4 / med if med > 0 else 0.0,
        "scale_ok": 3.0 <= (med4 / med if med > 0 else 0.0) <= 6.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--so", default=str(Path(__file__).resolve().parent / "build" / "highlevel_math_api.so"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "highlevel_math_api_results.jsonl"))
    parser.add_argument("--reps", type=int, default=100000)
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
    ]
    fn.restype = None
    stream = torch.npu.current_stream()._as_parameter_

    max_count = max(case[3] for case in CASES)
    pool = torch.ones(args.cores * max_count * 16, device="npu", dtype=torch.float16)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as handle:
        for name, api_id, dtype, count in CASES:
            dtype_code = 32 if dtype == "fp32" else 16
            record = {
                "case": name,
                "api": name.rsplit("_fp", 1)[0],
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
