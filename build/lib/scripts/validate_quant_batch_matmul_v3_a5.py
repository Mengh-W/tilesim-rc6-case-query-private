"""Run the supplied A5 MXFP4 QuantBatchMatmulV3 validation cases."""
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
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput  # noqa: E402
from ops.eng.quant_batch_matmul_v3.a5 import EngQuantBatchMatmulV3  # noqa: E402


CASES = [
    ([[2048, 1024], [32768, 1024], [32768, 16, 2], [2048, 16, 2]], 195.0462093, 43),
    ([[2048, 1024], [8192, 1024], [8192, 16, 2], [2048, 16, 2]], 53.07385714, 21),
    ([[2048, 2048], [4096, 2048], [4096, 32, 2], [2048, 32, 2]], 55.65997674, 43),
    ([[2048, 4096], [1024, 4096], [1024, 64, 2], [2048, 64, 2]], 32.36553488, 43),
    ([[2048, 4096], [4096, 4096], [4096, 64, 2], [2048, 64, 2]], 105.9190233, 43),
    ([[2048, 4096], [512, 4096], [512, 64, 2], [2048, 64, 2]], 19.76260465, 43),
    ([[2048, 8192], [4096, 8192], [4096, 128, 2], [2048, 128, 2]], 206.0987209, 43),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "quant_batch_matmul_v3_a5",
    )
    parser.add_argument("--trace-case", type=int, default=6, help="1-based case index; 0 disables trace export")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    target = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64)
    records = []
    for index, (shapes, measured_us, test_count) in enumerate(CASES, start=1):
        op = EngQuantBatchMatmulV3(
            OperatorInput(
                target=target,
                input_dict={"shapes": shapes},
                param=OperatorExtraParam(),
            )
        )
        result = op.run()
        simulated_us = float(result.latency)
        record = {
            "case": index,
            "shapes": shapes,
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
        }
        records.append(record)
        if args.trace_case == index:
            write_chrome_trace(
                result,
                "QuantBatchMatmulV3",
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
                "sim_over_measured_pct", "relative_error_pct", "base_block", "k_l1",
                "used_core_num", "fallback_count", "placeholder_count",
            ],
        )
        writer.writeheader()
        for record in records:
            writer.writerow({
                "case": record["case"],
                "shapes": json.dumps(record["shapes"], separators=(",", ":")),
                "measured_us": record["measured_us"],
                "test_count": record["test_count"],
                "simulated_us": record["simulated_us"],
                "sim_over_measured_pct": record["sim_over_measured_pct"],
                "relative_error_pct": record["relative_error_pct"],
                "base_block": json.dumps(record["branch"]["base_block"]),
                "k_l1": record["branch"]["k_l1"],
                "used_core_num": record["branch"]["used_core_num"],
                "fallback_count": len(record["costmodel_fallbacks"]),
                "placeholder_count": len(record["costmodel_placeholders"]),
            })

    print("| case | M | N | K | measured us | TileSim us | TileSim/measured | rel. error |")
    print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for record in records:
        m, k = record["shapes"][0]
        n = record["shapes"][1][0]
        print(
            f"| {record['case']} | {m} | {n} | {k} | {record['measured_us']:.6f} | "
            f"{record['simulated_us']:.6f} | {record['sim_over_measured_pct']:.2f}% | "
            f"{record['relative_error_pct']:+.2f}% |"
        )
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
