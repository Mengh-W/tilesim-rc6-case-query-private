"""Run the supplied A5 RmsNorm cases and compare with measured latency."""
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
from ops.eng.rms_norm.a5 import EngRmsNormA5  # noqa: E402


CASES = [
    ([[2048, 1024], [1024]], 7.553325581, 43),
    ([[2048, 4096], [4096]], 14.40008046, 87),
    ([[2048, 512], [512]], 5.937348837, 43),
    ([[2048, 64, 512], [512]], 151.7609302, 43),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "rms_norm_a5",
    )
    parser.add_argument("--trace-case", type=int, default=2, help="1-based case index; 0 disables trace")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import vfsimulator  # noqa: PLC0415

    target = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=28, aiv_core_num=56)
    records = []
    for index, (shapes, measured_us, test_count) in enumerate(CASES, start=1):
        op_input = EngRmsNormA5.op_input_convert(
            {
                "target": target,
                "input_dict": {"shapes": shapes},
                "extra_param": {
                    "fast_mode": True,
                    "output": {"retain_trace": args.trace_case == index},
                },
            }
        )
        op = EngRmsNormA5(op_input)
        result = op.run()
        simulated_us = float(result.latency)
        record = {
            "case": index,
            "shapes": shapes,
            "assumed_attrs": {
                "x_dtype": "BF16",
                "gamma_dtype": "FP32",
                "y_dtype": "BF16",
                "rstd_dtype": "FP32",
                "epsilon": 1e-6,
            },
            "measured_us": measured_us,
            "test_count": test_count,
            "simulated_us": simulated_us,
            "sim_over_measured_pct": simulated_us / measured_us * 100.0,
            "relative_error_pct": (simulated_us - measured_us) / measured_us * 100.0,
            "branch": op.branch_summary(),
            "costmodel_fallbacks": result._diagnostics.get("costmodel", {}).get("fallbacks", []),
            "costmodel_placeholders": result._diagnostics.get("costmodel", {}).get("placeholders", []),
            "component_latency": {name: getattr(result, name + "_time") for name in ("aic_cube", "aic_mte1", "aic_mte2", "aic_fixpipe", "aiv_vec", "aiv_mte2", "aiv_mte3")},
            "resource_busy_time": result.resource_busy_time,
            "event_summary": result.tuning_result.get("event_summary", {}),
            "fast_mode": result._diagnostics.get("fast_mode", {}),
            "vfsimulator_path": str(Path(vfsimulator.__file__).resolve()),
        }
        records.append(record)
        if args.trace_case == index:
            write_chrome_trace(
                result,
                "RmsNorm",
                path=args.output_dir / f"trace_case_{index:02d}.json",
            )

    json_path = args.output_dir / "comparison.json"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = args.output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "case", "shapes", "measured_us", "test_count", "simulated_us",
                "sim_over_measured_pct", "relative_error_pct", "row", "col",
                "tiling_key", "used_core_num", "ub_factor", "fallback_count",
                "placeholder_record_count",
            ],
        )
        writer.writeheader()
        for record in records:
            branch = record["branch"]
            writer.writerow({
                "case": record["case"],
                "shapes": json.dumps(record["shapes"], separators=(",", ":")),
                "measured_us": record["measured_us"],
                "test_count": record["test_count"],
                "simulated_us": record["simulated_us"],
                "sim_over_measured_pct": record["sim_over_measured_pct"],
                "relative_error_pct": record["relative_error_pct"],
                "row": branch["normalized_shape"]["row"],
                "col": branch["normalized_shape"]["col"],
                "tiling_key": branch["tiling_key"],
                "used_core_num": branch["launch"]["aiv"],
                "ub_factor": branch["ub_factor"],
                "fallback_count": len(record["costmodel_fallbacks"]),
                "placeholder_record_count": len(record["costmodel_placeholders"]),
            })

    print("| case | shapes | measured us | TileSim us | TileSim/measured | rel. error |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: |")
    for record in records:
        print(
            f"| {record['case']} | {record['shapes']} | {record['measured_us']:.6f} | "
            f"{record['simulated_us']:.6f} | {record['sim_over_measured_pct']:.2f}% | "
            f"{record['relative_error_pct']:+.2f}% |"
        )
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
