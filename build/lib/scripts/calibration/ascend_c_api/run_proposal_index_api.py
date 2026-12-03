#!/usr/bin/env python3
"""Run proposal/index Ascend C API-level benchmarks on 910B3."""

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
    ("arith_progression_fp16", 301, "fp16", 2048, 1),
    ("arith_progression_fp32", 301, "fp32", 1024, 1),
    ("arith_progression_int32", 301, "int32", 1024, 1),
    ("sort32_fp16", 302, "fp16", 256, 8),
    ("sort32_fp32", 302, "fp32", 256, 8),
    ("sort_fp16", 303, "fp16", 256, 8),
    ("sort_fp32", 303, "fp32", 256, 8),
    ("mrgsort_fp16", 304, "fp16", 32, 1),
    ("mrgsort_fp32", 304, "fp32", 32, 1),
    ("extract_fp16", 305, "fp16", 256, 8),
    ("extract_fp32", 305, "fp32", 256, 8),
    ("gather_mask_fp16", 306, "fp16", 512, 4),
    ("gather_mask_fp32", 306, "fp32", 512, 4),
    ("select_with_bytes_mask_fp16", 307, "fp16", 128, 1),
    ("select_with_bytes_mask_fp32", 307, "fp32", 64, 1),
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


def time_case(fn, stream, pool, reps: int, api_id: int, count: int,
              dtype_code: int, repeat_time: int, cores: int) -> dict:
    def one(run_reps: int) -> None:
        fn(cores, stream, ctypes.c_void_p(pool.data_ptr()), run_reps,
           api_id, count, dtype_code, repeat_time)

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
    parser.add_argument("--so", default=str(Path(__file__).resolve().parent / "build" / "proposal_index_api.so"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "proposal_index_api_results.jsonl"))
    parser.add_argument("--reps", type=int, default=100000)
    parser.add_argument("--cores", type=int, default=20)
    parser.add_argument("--device", type=int, default=int(os.environ.get("NPU_DEV", "0")))
    parser.add_argument("--case", action="append", default=[],
                        help="Run only matching case name or API prefix. Can be repeated.")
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
    pool_bytes = args.cores * max_count * 256
    pool = torch.ones(pool_bytes, device="npu", dtype=torch.uint8)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for name, api_id, dtype, count, repeat_time in CASES:
            api = name.rsplit("_fp", 1)[0]
            if args.case and not any(item in {name, api} for item in args.case):
                continue
            dtype_code = 100 if dtype == "int32" else 32 if dtype == "fp32" else 16
            record = {
                "case": name,
                "api": api,
                "dtype": dtype,
                "count": count,
                "repeat_time": repeat_time,
                "reps": args.reps,
                "cores": args.cores,
                "device": args.device,
            }
            try:
                record.update(time_case(fn, stream, pool, args.reps, api_id,
                                        count, dtype_code, repeat_time, args.cores))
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
