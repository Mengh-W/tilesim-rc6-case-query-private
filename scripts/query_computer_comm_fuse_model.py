#!/usr/bin/env python3
"""Run a new Fusion Case through TileSim's frozen Computer-Comm-Fuse-Model online inference path.

Example:
  python scripts/query_computer_comm_fuse_model.py \
      --op MoeDistributeDispatchV3 \
      --case-json examples/computer_comm_fuse_model/new_v3_dispatch_ep2_b48.json \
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
    computer_comm_fuse_model = result.get("tiling_info", {}).get("computer_comm_fuse_model", {})
    return {
        "op_name": result.get("op_name"),
        "latency_us": result.get("latency"),
        "query_mode": computer_comm_fuse_model.get("query_mode"),
        "case_id": computer_comm_fuse_model.get("case_id"),
        "domain": computer_comm_fuse_model.get("domain"),
        "node_scale": computer_comm_fuse_model.get("node_scale"),
        "selected_target": computer_comm_fuse_model.get("selected_latency_target"),
        "mean_us": computer_comm_fuse_model.get("e2e_us", {}).get("mean"),
        "persistent_us": computer_comm_fuse_model.get("e2e_us", {}).get("persistent"),
        "critical_us": computer_comm_fuse_model.get("e2e_us", {}).get("critical"),
        "stage1_us": computer_comm_fuse_model.get("stage1_us"),
        "stage1_uncalibrated_us": computer_comm_fuse_model.get("stage1_uncalibrated_us"),
        "hardware_calibration": computer_comm_fuse_model.get("hardware_calibration"),
        "feature_generation": computer_comm_fuse_model.get("feature_generation"),
        "native_dsl_feature_parity_certified": computer_comm_fuse_model.get("native_dsl_feature_parity_certified"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--op", required=True, choices=OPERATORS)
    parser.add_argument("--case-json", required=True, type=Path,
                        help="JSON metadata for a new Case; it need not exist in historical data")
    parser.add_argument("--target", default="critical", choices=TARGETS)
    hardware_group = parser.add_mutually_exclusive_group()
    hardware_group.add_argument("--arch", default="950DT_9582",
                                help="built-in hardware architecture (default: 950DT_9582)")
    hardware_group.add_argument("--hardware-config", type=Path,
                                help="custom TileSim hardware YAML; must retain spec_name 950DT_9582 for this fitted model")
    parser.add_argument("--no-hardware-calibration", action="store_true",
                        help="disable TileSim hardware-parameter adjustment and use the frozen reference prediction")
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
    target = (
        {"type": "custom", "config_path": str(args.hardware_config.resolve())}
        if args.hardware_config
        else {"type": "builtin", "arch": args.arch}
    )
    request = {
        "op_name": args.op,
        "backend_type": "theo",
        "target": target,
        "input_dict": {"computer_comm_fuse_model": query},
        "extra_param": {
            "computer_comm_fuse_model_latency_target": args.target,
            "computer_comm_fuse_model_hardware_calibration": not args.no_hardware_calibration,
        },
    }
    # The frozen Computer-Comm-Fuse-Model runtime prints its one-time integrity banner to stdout.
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
