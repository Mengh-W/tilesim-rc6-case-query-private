# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Centralised output-directory helper.

Layout::

    output/
    ├── {op_name}/          # per-operator files (trace, debug dumps)
    │   └── trace.json
    └── reports/            # aggregated CSV reports from ST tests

Usage::

    from core.common.output_path import get_op_output_path, get_report_path

    # Operator trace
    path = get_op_output_path("matmul_l0", "trace.json")

    # ST report
    path = get_report_path("tile_op_check_result.csv")
"""

from pathlib import Path

# Project root: this file lives at core/common/output_path.py → 3 levels up.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_OUTPUT_ROOT = _PROJECT_ROOT / "output"


def get_op_output_path(op_name: str, filename: str) -> Path:
    """Return ``output/<op_name>/<filename>``, creating the directory if needed.

    Use this for per-operator files such as traces and debug dumps.
    """
    path = _OUTPUT_ROOT / op_name / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def get_report_path(filename: str) -> Path:
    """Return ``output/reports/<filename>``, creating the directory if needed.

    Use this for aggregated CSV reports produced by ST accuracy tests.
    """
    path = _OUTPUT_ROOT / "reports" / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    return path
