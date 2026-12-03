"""Run and compare the supplied A5 TransposeQuantBatchMatMul case."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.arch import ArchName, BuiltinHardwareTarget  # noqa: E402
from core.common.trace_export import write_chrome_trace  # noqa: E402
from core.pipeline.basic_operator import OperatorInput  # noqa: E402
from ops.eng.transpose_quant_batch_mat_mul.a5 import (  # noqa: E402
    EngTransposeQuantBatchMatMul,
    TransposeQuantBatchMatMulExtraParam,
)


SHAPES = [
    [2048, 8, 4096],
    [8, 4096, 1024],
    [2048, 8, 64, 2],
    [8, 64, 1024, 2],
]
MEASURED_US = 218.1622558
TEST_COUNT = 43


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "output" / "transpose_quant_batch_mat_mul_a5",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    op = EngTransposeQuantBatchMatMul(
        OperatorInput(
            target=BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64),
            input_dict={"shapes": SHAPES},
            param=TransposeQuantBatchMatMulExtraParam(),
        )
    )
    result = op.run()
    simulated_us = float(result.latency)
    record = {
        "shapes": SHAPES,
        "measured_us": MEASURED_US,
        "test_count": TEST_COUNT,
        "simulated_us": simulated_us,
        "sim_over_measured_pct": simulated_us / MEASURED_US * 100.0,
        "relative_error_pct": (simulated_us - MEASURED_US) / MEASURED_US * 100.0,
        "branch": op.branch_summary(),
        "costmodel_fallbacks": result._diagnostics.get("costmodel", {}).get("fallbacks", []),
        "costmodel_placeholders": result._diagnostics.get("costmodel", {}).get("placeholders", []),
        "component_latency": {name: getattr(result, name + "_time") for name in ("aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe", "aiv_vec", "aiv_mte2", "aiv_mte3")},
        "resource_busy_time": result.resource_busy_time,
    }
    (args.output_dir / "comparison.json").write_text(
        json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    with (args.output_dir / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "shapes", "measured_us", "test_count", "simulated_us",
            "sim_over_measured_pct", "relative_error_pct", "base_block",
            "used_core_num", "fallback_count", "placeholder_count",
        ])
        writer.writeheader()
        writer.writerow({
            "shapes": json.dumps(SHAPES, separators=(",", ":")),
            "measured_us": MEASURED_US,
            "test_count": TEST_COUNT,
            "simulated_us": simulated_us,
            "sim_over_measured_pct": record["sim_over_measured_pct"],
            "relative_error_pct": record["relative_error_pct"],
            "base_block": json.dumps(record["branch"]["base_block"]),
            "used_core_num": record["branch"]["used_core_num"],
            "fallback_count": len(record["costmodel_fallbacks"]),
            "placeholder_count": len(record["costmodel_placeholders"]),
        })
    write_chrome_trace(result, "TransposeQuantBatchMatMul", path=args.output_dir / "trace.json")

    print("| B | M | N | K | measured us | TileSim us | TileSim/measured | rel. error |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    print(
        f"| 8 | 2048 | 1024 | 4096 | {MEASURED_US:.6f} | {simulated_us:.6f} | "
        f"{record['sim_over_measured_pct']:.2f}% | {record['relative_error_pct']:+.2f}% |"
    )
    print(f"JSON: {args.output_dir / 'comparison.json'}")
    print(f"CSV: {args.output_dir / 'comparison.csv'}")


if __name__ == "__main__":
    main()
