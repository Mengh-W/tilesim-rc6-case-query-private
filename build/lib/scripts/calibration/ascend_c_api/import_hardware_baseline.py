#!/usr/bin/env python3
"""Import measured Ascend C API cases into an auditable TileSim baseline.

The generated file contains hardware measurements and TileOp construction
specifications.  It intentionally does not freeze TileSim predictions: tests
must call the current ASCEND_C_API implementation and compare it with the
measured cycles.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path


DEFAULT_THRESHOLDS = {
    "ape_pct": 5.0,
    "mape_pct": 3.0,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="Experiment cases.json")
    parser.add_argument("--report", type=Path, required=True, help="validation_report.json")
    parser.add_argument("--output", type=Path, required=True, help="Baseline JSON to create")
    parser.add_argument("--baseline-id", required=True)
    parser.add_argument("--description", default="Ascend C API hardware accuracy baseline")
    parser.add_argument("--family", default="basic_vector")
    parser.add_argument("--status", action="append", default=[])
    parser.add_argument("--max-ape-pct", type=float)
    parser.add_argument("--ape-gate-pct", type=float, default=DEFAULT_THRESHOLDS["ape_pct"])
    parser.add_argument("--mape-gate-pct", type=float, default=DEFAULT_THRESHOLDS["mape_pct"])
    parser.add_argument("--include-api", action="append", default=[])
    parser.add_argument("--exclude-api", action="append", default=[])
    parser.add_argument("--expected-count", type=int)
    return parser.parse_args()


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _select_rows(
    report: dict[str, object],
    *,
    family: str,
    statuses: set[str],
    max_ape_pct: float | None,
    includes: set[str],
    excludes: set[str],
) -> list[dict[str, object]]:
    rows = []
    for row in report.get("case_results", []):
        api = str(row.get("api"))
        if row.get("family") != family:
            continue
        if statuses and row.get("status") not in statuses:
            continue
        if max_ape_pct is not None and (
            row.get("ape_pct") is None or float(row["ape_pct"]) > max_ape_pct
        ):
            continue
        if includes and api not in includes:
            continue
        if api in excludes:
            continue
        rows.append(row)
    return sorted(rows, key=lambda item: str(item["case_id"]))


def _make_baseline(args: argparse.Namespace) -> dict[str, object]:
    raw_cases = _load_json(args.cases)
    report = _load_json(args.report)
    if not isinstance(raw_cases, list) or not isinstance(report, dict):
        raise ValueError("cases must be a list and report must be an object")

    cases_by_id = {str(case["case_id"]): case for case in raw_cases}
    if len(cases_by_id) != len(raw_cases):
        raise ValueError("duplicate case_id in cases input")

    includes = set(args.include_api)
    excludes = set(args.exclude_api)
    statuses = set(args.status)
    selected = _select_rows(
        report,
        family=args.family,
        statuses=statuses,
        max_ape_pct=args.max_ape_pct,
        includes=includes,
        excludes=excludes,
    )
    if args.expected_count is not None and len(selected) != args.expected_count:
        raise ValueError(f"selected {len(selected)} cases, expected {args.expected_count}")
    if not selected:
        raise ValueError("selection produced no cases")

    imported = []
    contracts = set()
    for row in selected:
        case_id = str(row["case_id"])
        source_case = cases_by_id.get(case_id)
        if source_case is None:
            raise ValueError(f"{case_id}: missing from cases input")
        model = source_case.get("tilesim")
        if not isinstance(model, dict):
            raise ValueError(f"{case_id}: missing TileSim construction specification")

        measured = float(row["measured_api_cycles"])
        if not math.isfinite(measured):
            raise ValueError(f"{case_id}: non-finite measured cycles")
        measurement_contract = str(row["measurement_contract"])
        prediction_contract = str(row["prediction_contract"])
        if measurement_contract != prediction_contract:
            raise ValueError(f"{case_id}: measurement and prediction contracts differ")
        if row.get("correctness") != "PASS" or row.get("structure") != "PASS":
            raise ValueError(f"{case_id}: correctness/structure gate is not PASS")
        contracts.add(measurement_contract)

        item = {
            "case_id": case_id,
            "family": row["family"],
            "api": row["api"],
            "dtype": row["dtype"],
            "count": row["count"],
            "measured_cycles": measured,
            "correctness": row["correctness"],
            "structure": row["structure"],
            "model": model,
        }
        if "independent_rerun" in row:
            item["independent_rerun"] = row["independent_rerun"]
        imported.append(item)

    if len(contracts) != 1:
        raise ValueError(f"selection has multiple measurement contracts: {sorted(contracts)}")

    summary = report.get("summary", {})
    gates = {
        "ape_pct": args.ape_gate_pct,
        "mape_pct": args.mape_gate_pct,
    }
    hardware_keys = (
        "device_model",
        "clock_mhz",
        "cann_version",
        "driver_version",
        "firmware_version",
        "usable_aic",
        "usable_aiv",
        "physical_aicore",
    )
    hardware = {key: summary[key] for key in hardware_keys if key in summary}

    return {
        "schema_version": 1,
        "baseline_id": args.baseline_id,
        "description": args.description,
        "architecture": summary.get("tilesim_arch") or summary.get("device_model"),
        "measurement_contract": next(iter(contracts)),
        "hardware": hardware,
        "accuracy_gates": gates,
        "selection": {
            "family": args.family,
            "statuses": sorted(statuses),
            "max_ape_pct": args.max_ape_pct,
            "included_apis": sorted(includes),
            "excluded_apis": sorted(excludes),
        },
        "source": {
            "cases_file": args.cases.name,
            "cases_sha256": _sha256(args.cases),
            "report_file": args.report.name,
            "report_sha256": _sha256(args.report),
        },
        "case_count": len(imported),
        "cases": imported,
    }


def main() -> int:
    args = _parse_args()
    baseline = _make_baseline(args)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(baseline, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "cases": baseline["case_count"]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
