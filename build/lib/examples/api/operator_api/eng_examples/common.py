# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""示例共用的路径、硬件目标和结果输出；仿真调用保留在各示例中。"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import tilesim as ts

EXAMPLE_DIR = Path(__file__).resolve().parent
REPO_ROOT = EXAMPLE_DIR.parents[3]
DEFAULT_OUTPUT = REPO_ROOT / "output" / "eng_examples"


def target() -> ts.BuiltinHardwareTarget:
    return ts.BuiltinHardwareTarget(ts.ArchName.N910B1, aic_core_num=2, aiv_core_num=4)


def output_options(output_dir: Path) -> ts.OutputOptions:
    return ts.OutputOptions(
        output_dir=output_dir,
        export_chrome_trace=True,
        export_event_trace=True,
        export_pipe_utilization=True,
        export_diagnostics=True,
    )


def parse_args(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def write_results(output_dir: Path, results: dict) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "results.json"
    path.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"results: {path.resolve()}")
    return results


def summarize(name: str, result: ts.OperatorResult) -> dict:
    if not math.isfinite(result.latency) or result.latency <= 0:
        raise RuntimeError(f"{name}: invalid latency {result.latency}")
    summary = {
        "latency_us": result.latency,
        "cube_us": result.aic_cube_time,
        "vector_us": result.aiv_vec_time,
        "data_transfer_bytes": result.data_transfer,
        "event_count": len(result.trace or []),
        "schedule": result.tuning_result.get("schedule", {}),
    }
    print(f"{name}: {result.latency:.6f} us, events={summary['event_count']}")
    return summary


def check_service_result(name: str, result: dict) -> dict:
    # 服务 API 捕获异常并返回 error 字典；不能只检查 Python 是否抛异常。
    if "error" in result:
        raise RuntimeError(f"{name}: {result['error']}\n{result.get('error_stack', '')}")
    if not math.isfinite(result["latency"]) or result["latency"] <= 0:
        raise RuntimeError(f"{name}: invalid latency {result['latency']}")
    print(f"{name}: {result['latency']:.6f} us")
    return result
