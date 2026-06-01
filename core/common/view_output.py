# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""CLI viewer for tilesim output files.

Usage::

    # List everything
    python -m core.common.view_output

    # Show a specific operator's trace summary
    python -m core.common.view_output trace matmul_l0

    # Show a CSV report
    python -m core.common.view_output report tile_op_check_result.csv
"""

import json
import logging
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

from core.common.output_path import _OUTPUT_ROOT


def _list_all():
    if not _OUTPUT_ROOT.exists():
        logger.info("output/ does not exist yet — run an operator first.")
        return

    print(f"output/  ({_OUTPUT_ROOT})\n")

    # Per-operator directories
    op_dirs = sorted(p for p in _OUTPUT_ROOT.iterdir() if p.is_dir() and p.name != "reports")
    if op_dirs:
        logger.info("  Operators:")
        for op_dir in op_dirs:
            files = list(op_dir.iterdir())
            logger.info(f"    {op_dir.name}/")
            for f in sorted(files):
                size = f.stat().st_size
                logger.info(f"      {f.name}  ({size:,} bytes)")

    # Reports
    report_dir = _OUTPUT_ROOT / "reports"
    if report_dir.exists():
        reports = sorted(report_dir.iterdir())
        if reports:
            print("\n  Reports:")
            for f in reports:
                print(f"    {f.name}  ({f.stat().st_size:,} bytes)")


def _show_trace(op_name: str):
    path = _OUTPUT_ROOT / op_name / "trace.json"
    if not path.exists():
        print(f"No trace found for '{op_name}'. Available operators:")
        _list_all()
        return

    with open(path) as f:
        data = json.load(f)

    events = data.get("traceEvents", [])
    x_events = [e for e in events if e.get("ph") == "X"]

    print(f"Trace: output/{op_name}/trace.json")
    print(f"  Total events : {len(events)}  (X events: {len(x_events)})")

    # Group X events by (pid, tid)
    timeline: dict[tuple, list] = {}
    for e in x_events:
        key = (e.get("pid", ""), e.get("tid", ""))
        timeline.setdefault(key, []).append(e)

    print()
    for (pid, tid), evts in sorted(timeline.items()):
        evts_sorted = sorted(evts, key=lambda e: e["ts"])
        total_dur = sum(e["dur"] for e in evts_sorted)
        print(f"  [{pid} / {tid}]  {len(evts_sorted)} ops,  total={total_dur:.4f} us")
        for e in evts_sorted:
            ts, dur = e["ts"], e["dur"]
            print(f"    {ts:10.4f} ──{ts+dur:10.4f}  ({dur:8.4f})  {e['name']}")


def _show_report(filename: str):
    try:
        import pandas as pd
    except ImportError:
        print("pandas is required to view reports: pip install pandas")
        return

    path = _OUTPUT_ROOT / "reports" / filename
    if not path.exists():
        print(f"Report not found: {path}")
        return

    df = pd.read_csv(path)
    print(f"Report: output/reports/{filename}  ({len(df)} rows)\n")
    with pd.option_context("display.max_rows", None, "display.width", 120):
        print(df.to_string(index=False))


def main():
    args = sys.argv[1:]

    if not args:
        _list_all()
        return

    cmd = args[0]
    if cmd == "trace":
        if len(args) < 2:
            print("Usage: python -m core.common.view_output trace <op_name>")
        else:
            _show_trace(args[1])
    elif cmd == "report":
        if len(args) < 2:
            print("Usage: python -m core.common.view_output report <filename.csv>")
        else:
            _show_report(args[1])
    else:
        print(f"Unknown command '{cmd}'. Use: trace <op_name> | report <file.csv>")
        _list_all()


if __name__ == "__main__":
    main()
