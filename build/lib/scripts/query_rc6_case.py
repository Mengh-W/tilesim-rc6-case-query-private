#!/usr/bin/env python3
"""Run a new Fusion Case through TileSim's frozen RC6 online inference path.

Example:
  python scripts/query_rc6_case.py \
      --op MoeDistributeDispatchV3 \
      --case-json examples/rc6_case_query/new_v3_dispatch_ep2_b48.json \
      --target critical
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.operator_api.op_latency_predict import op_latency_predict  # noqa: E402

OPERATORS = (
    "MoeDistributeDispatchV2",
    "MoeDistributeCombineV2",
    "MoeDistributeDispatchV3",
    "MoeDistributeCombineV3",
)
TARGETS = ("mean", "persistent", "critical")


def _summary(result: dict) -> dict:
    rc6 = result.get("tiling_info", {}).get("rc6", {})
    return {
        "op_name": result.get("op_name"),
        "latency_us": result.get("latency"),
        "query_mode": rc6.get("query_mode"),
        "case_id": rc6.get("case_id"),
        "domain": rc6.get("domain"),
        "node_scale": rc6.get("node_scale"),
        "selected_target": rc6.get("selected_latency_target"),
        "mean_us": rc6.get("e2e_us", {}).get("mean"),
        "persistent_us": rc6.get("e2e_us", {}).get("persistent"),
        "critical_us": rc6.get("e2e_us", {}).get("critical"),
        "stage1_us": rc6.get("stage1_us"),
        "feature_generation": rc6.get("feature_generation"),
        "native_dsl_feature_parity_certified": rc6.get("native_dsl_feature_parity_certified"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True, choices=OPERATORS)
    parser.add_argument("--case-json", required=True, type=Path,
                        help="JSON metadata for a new Case; it need not exist in historical data")
    parser.add_argument("--target", default="critical", choices=TARGETS)
    parser.add_argument("--arch", default="950DT_9582")
    parser.add_argument("--include-feature-ledger", action="store_true",
                        help="include generated 40+8 rows in the response for debugging")
    parser.add_argument("--summary-only", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    logging.disable(logging.INFO)
    try:
        case = json.loads(args.case_json.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        parser.error(f"invalid JSON in {args.case_json}: {exc}")
    if not isinstance(case, dict):
        parser.error("--case-json must contain a JSON object")

    query = {"case": case}
    if args.include_feature_ledger:
        query["include_feature_ledger"] = True
    request = {
        "op_name": args.op,
        "backend_type": "theo",
        "target": {"type": "builtin", "arch": args.arch},
        "input_dict": {"rc6_case_query": query},
        "extra_param": {"rc6_latency_target": args.target},
    }
    # The frozen RC6 runtime prints its one-time integrity banner to stdout.
    # Capture it so this CLI emits one valid JSON document.
    with contextlib.redirect_stdout(io.StringIO()):
        result = op_latency_predict(request)

    if args.summary_only and isinstance(result, dict) and "error" not in result:
        result = _summary(result)
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 1 if isinstance(result, dict) and "error" in result else 0


if __name__ == "__main__":
    raise SystemExit(main())
