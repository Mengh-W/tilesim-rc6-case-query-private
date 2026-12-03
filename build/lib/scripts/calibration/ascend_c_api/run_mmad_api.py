#!/usr/bin/env python3
"""Run Mmad Ascend C API-level benchmark on 910B3."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import statistics
from pathlib import Path

import torch
import torch_npu  # noqa: F401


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


def time_case(fn, stream, pool, reps: int, cores: int) -> dict:
    def one(run_reps: int) -> None:
        fn(cores, stream, ctypes.c_void_p(pool.data_ptr()), run_reps)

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
    parser.add_argument("--so", default=str(Path(__file__).resolve().parent / "build" / "mmad_api.so"))
    parser.add_argument("--out", default=str(Path(__file__).resolve().parents[3] / "output" / "ascend_c_api" / "mmad_api_results.jsonl"))
    parser.add_argument("--reps", type=int, default=50000)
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
    ]
    fn.restype = None
    stream = torch.npu.current_stream()._as_parameter_
    pool = torch.ones(args.cores * 1024, device="npu", dtype=torch.uint8)

    record = {
        "case": "mmad_fp16_fp32_m16n16k16",
        "api": "mmad",
        "dtype": "fp16_fp32",
        "m": 16,
        "n": 16,
        "k": 16,
        "reps": args.reps,
        "cores": args.cores,
        "device": args.device,
    }
    try:
        record.update(time_case(fn, stream, pool, args.reps, args.cores))
        record["status"] = "pass"
    except Exception as error:  # noqa: BLE001
        record["status"] = "fail"
        record["error"] = repr(error)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
