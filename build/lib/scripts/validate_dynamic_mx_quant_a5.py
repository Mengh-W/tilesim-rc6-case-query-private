"""Run the supplied A5 DynamicMxQuant cases and compare with measured latency."""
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
from ops.eng.dynamic_mx_quant.a5 import EngDynamicMxQuant  # noqa: E402


CASES = [
    ([12288, 4096], 88.57660465, 43),
    ([2048, 1024], 7.824921875, 64),
    ([2048, 4096], 13.08231008, 129),
    ([2048, 8, 4096], 101.0312791, 43),
    ([2048, 8192], 19.20876744, 43),
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "dynamic_mx_quant_a5",
    )
    parser.add_argument("--trace-case", type=int, default=2, help="1-based case index; 0 disables trace")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    import vfsimulator  # noqa: PLC0415

    target = BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=64)
    records = []
    for index, (shape, measured_us, test_count) in enumerate(CASES, start=1):
        op = EngDynamicMxQuant(
            OperatorInput(
                target=target,
                input_dict={"shape": shape},
                param=OperatorExtraParam(),
            )
        )
        result = op.run()
        simulated_us = float(result.latency)
        record = {
            "case": index,
            "shape": shape,
            "assumed_attrs": {
                "input_dtype": "BF16",
                "axis": -1,
                "round_mode": "rint",
                "dst_type": "FLOAT4_E2M1",
                "blocksize": 32,
                "scale_alg": 0,
                "dst_type_max": 0.0,
                "max_low_bound": 0.0,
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
            "vfsimulator_path": str(Path(vfsimulator.__file__).resolve()),
        }
        records.append(record)
        if args.trace_case == index:
            write_chrome_trace(
                result,
                "DynamicMxQuant",
                path=args.output_dir / f"trace_case_{index:02d}.json",
            )

    json_path = args.output_dir / "comparison.json"
    json_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    csv_path = args.output_dir / "comparison.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=[
                "case", "shape", "measured_us", "test_count", "simulated_us",
                "sim_over_measured_pct", "relative_error_pct", "used_core_num",
                "ub_row_loops", "ub_normal_rows", "ub_tail_rows", "ub_tail_upper_bound_pct",
                "fallback_count", "placeholder_record_count",
            ],
        )
        writer.writeheader()
        for record in records:
            branch = record["branch"]
            writer.writerow({
                "case": record["case"],
                "shape": json.dumps(record["shape"], separators=(",", ":")),
                "measured_us": record["measured_us"],
                "test_count": record["test_count"],
                "simulated_us": record["simulated_us"],
                "sim_over_measured_pct": record["sim_over_measured_pct"],
                "relative_error_pct": record["relative_error_pct"],
                "used_core_num": branch["launch"]["aiv"],
                "ub_row_loops": branch["ub_rows"]["loops"],
                "ub_normal_rows": branch["ub_rows"]["normal"],
                "ub_tail_rows": branch["ub_rows"]["tail"],
                "ub_tail_upper_bound_pct": branch["ub_tail_upper_bound_pct"],
                "fallback_count": len(record["costmodel_fallbacks"]),
                "placeholder_record_count": len(record["costmodel_placeholders"]),
            })

    print("| case | shape | measured us | TileSim us | TileSim/measured | rel. error |")
    print("| ---: | :--- | ---: | ---: | ---: | ---: |")
    for record in records:
        print(
            f"| {record['case']} | {record['shape']} | {record['measured_us']:.6f} | "
            f"{record['simulated_us']:.6f} | {record['sim_over_measured_pct']:.2f}% | "
            f"{record['relative_error_pct']:+.2f}% |"
        )
    print(f"JSON: {json_path}")
    print(f"CSV: {csv_path}")


if __name__ == "__main__":
    main()
