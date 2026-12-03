#!/usr/bin/env python3
# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Generic CAModel(msprof simulator) vs TileSim trace accuracy diff.

This tool is **not** FlashAttention-specific. All op / resource / data-path
normalization lives in a YAML registry (``--mapping-config``); the parser core
only knows how to walk Chrome-trace events (CAModel) and TileSim trace events.

Three layers, each independently testable:

* ``parse_camodel`` / ``parse_tilesim`` — raw events -> normalized ``Item`` list.
* ``aggregate`` — ``Item`` list -> ``SideStats`` (instruction counts, data-path
  bytes, per-component time, unmapped events).
* ``build_diff`` + ``render_markdown`` / ``render_csv`` — two ``SideStats`` ->
  aligned diff report.

Version 1 only strictly checks **instruction counts** and **data-transfer
bytes**. Time is reported as a per-component total only; overlap / non-overlap
is marked ``unknown``.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import yaml


# --------------------------------------------------------------------------- #
# Normalized intermediate
# --------------------------------------------------------------------------- #
@dataclass
class Item:
    """One normalized contribution from a single raw event.

    A data-movement event typically fills both ``instruction_key`` (it counts
    as one instruction) and ``data_path_key`` + ``bytes`` (it also moves data).
    """

    source: str
    instruction_key: str | None = None
    data_path_key: str | None = None
    bytes: float = 0.0
    component: str | None = None
    duration_us: float = 0.0
    #: set when the raw event matched no instruction rule, so nothing is
    #: silently dropped. Tracked under ``SideStats.unmapped``.
    unmapped_label: str | None = None


@dataclass
class SideStats:
    source: str
    instructions: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))
    data_paths: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    components: defaultdict[str, float] = field(default_factory=lambda: defaultdict(float))
    unmapped: defaultdict[str, int] = field(default_factory=lambda: defaultdict(int))


# --------------------------------------------------------------------------- #
# Config helpers
# --------------------------------------------------------------------------- #
_SRC_RE = re.compile(r"Src:([^,]+)")
_DST_RE = re.compile(r"Dst:([^,]+)")


def load_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping-config registry."""
    with open(Path(path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"mapping-config {path} must be a YAML mapping")
    return cfg


def _camodel_instruction_map(entries: Iterable[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Build ``(name, tid) -> instruction_key`` for CAModel events."""
    out: dict[tuple[str, str], str] = {}
    for entry in entries or []:
        out[(entry["name"], entry["tid"])] = entry["key"]
    return out


def _path_map(entries: Iterable[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Build ``(src, dst) -> path_key`` for CAModel ``detail`` endpoints."""
    out: dict[tuple[str, str], str] = {}
    for entry in entries or []:
        out[(entry["src"], entry["dst"])] = entry["key"]
    return out


def _tilesim_instruction_map(entries: Iterable[dict[str, Any]]) -> dict[tuple[str, str], str]:
    """Build ``(op, resource) -> instruction_key`` for TileSim events.

    ``resource: "*"`` acts as a wildcard and is stored separately so the
    lookup can fall back to it.
    """
    exact: dict[tuple[str, str], str] = {}
    wildcard: dict[str, str] = {}
    for entry in entries or []:
        op, resource, key = entry["op"], entry["resource"], entry["key"]
        if resource == "*":
            wildcard[op] = key
        else:
            exact[(op, resource)] = key
    return {"exact": exact, "wildcard": wildcard}


def _tilesim_path_map(entries: Iterable[dict[str, Any]]) -> dict[str, str]:
    """Build ``TileSim data_transfer key -> normalized path_key``."""
    return {entry["key"]: entry["path"] for entry in entries or []}


def _resolve_tilesim_instruction(
    op: str, resource: str, instr_map: dict[str, Any]
) -> str | None:
    """Exact ``(op, resource)`` first, then ``(op, "*")`` wildcard."""
    return instr_map["exact"].get((op, resource)) or instr_map["wildcard"].get(op)


# --------------------------------------------------------------------------- #
# Layer 1: parsers
# --------------------------------------------------------------------------- #
def _camodel_events(trace: Any) -> list[dict[str, Any]]:
    """Accept either a top-level ``{traceEvents: [...]}`` dict or a bare list."""
    if isinstance(trace, dict):
        events = trace.get("traceEvents", [])
    elif isinstance(trace, list):
        events = trace
    else:
        events = []
    return [e for e in events if isinstance(e, dict)]


def parse_camodel(trace: Any, cfg: dict[str, Any]) -> list[Item]:
    """Parse a CAModel(msprof) trace into normalized ``Item``s.

    Config-driven: ``camodel.ignore_tids`` drops sync/scalar/control events;
    ``camodel.instructions`` maps ``(name, tid) -> key``; unmatched events go to
    ``unmapped`` instead of being silently lost; data-movement events with
    ``process_bytes`` are path-classified via ``camodel.data_paths`` after
    applying ``camodel.endpoint_aliases`` to the parsed ``Src/Dst``.
    """
    ccfg = cfg.get("camodel", {}) or {}
    ignore = set(ccfg.get("ignore_tids", []) or [])
    instr_map = _camodel_instruction_map(ccfg.get("instructions", []))
    aliases = ccfg.get("endpoint_aliases", {}) or {}
    pmap = _path_map(ccfg.get("data_paths", []))
    comp_map = ccfg.get("components", {}) or {}

    items: list[Item] = []
    for event in _camodel_events(trace):
        if event.get("ph", "X") != "X":
            continue
        tid = str(event.get("tid") or "")
        if tid in ignore:
            continue
        name = str(event.get("name") or "")
        key = instr_map.get((name, tid))
        component = comp_map.get(tid)
        duration = float(event.get("dur") or 0.0)
        item = Item(
            source="camodel",
            instruction_key=key,
            component=component,
            duration_us=duration,
            unmapped_label=None if key else f"{name}@{tid}",
        )

        args = event.get("args") or {}
        raw_bytes = args.get("process_bytes")
        if raw_bytes is not None:
            detail = str(args.get("detail") or "")
            src_m, dst_m = _SRC_RE.search(detail), _DST_RE.search(detail)
            if src_m and dst_m:
                src = aliases.get(src_m.group(1), src_m.group(1))
                dst = aliases.get(dst_m.group(1), dst_m.group(1))
                path_key = pmap.get((src, dst))
                if path_key is not None:
                    item.data_path_key = path_key
                    item.bytes = float(raw_bytes)
        items.append(item)
    return items


def parse_tilesim(trace: dict[str, Any], cfg: dict[str, Any]) -> list[Item]:
    """Parse a TileSim trace (``write_tilesim_trace`` output) into ``Item``s.

    Instruction counts come from per-event ``(op, resource)`` lookup. Data
    bytes come from the aggregated ``summary.data_transfer_by_path_bytes`` (more
    robust than per-event ``data_transfer``); per-event ``data_transfer`` is
    used as a cross-check fallback when the summary is absent. Per-component
    time is summed from event durations keyed by ``resource``.
    """
    tcfg = cfg.get("tilesim", {}) or {}
    instr_map = _tilesim_instruction_map(tcfg.get("instructions", []))
    pmap = _tilesim_path_map(tcfg.get("data_paths", []))

    items: list[Item] = []
    events = trace.get("events", []) if isinstance(trace, dict) else []
    fallback_paths: dict[str, float] = defaultdict(float)
    for event in events:
        if not isinstance(event, dict):
            continue
        op = str(event.get("op") or "")
        resource = str(event.get("resource") or "")
        key = _resolve_tilesim_instruction(op, resource, instr_map)
        item = Item(
            source="tilesim",
            instruction_key=key,
            component=resource or None,
            duration_us=float(event.get("duration") or 0.0),
            unmapped_label=None if key else f"{op}@{resource}",
        )
        for raw_path, nbytes in (event.get("data_transfer") or {}).items():
            fallback_paths[raw_path] += float(nbytes or 0.0)
        items.append(item)

    summary = (trace.get("summary") or {}) if isinstance(trace, dict) else {}
    summary_paths = summary.get("data_transfer_by_path_bytes") or {}
    path_source = summary_paths if summary_paths else dict(fallback_paths)
    for raw_path, nbytes in path_source.items():
        path_key = pmap.get(raw_path)
        if path_key is None:
            continue
        items.append(Item(source="tilesim", data_path_key=path_key, bytes=float(nbytes or 0.0)))
    return items


# --------------------------------------------------------------------------- #
# Layer 2: aggregator
# --------------------------------------------------------------------------- #
def aggregate(items: Iterable[Item], source: str) -> SideStats:
    """Fold normalized ``Item``s into a ``SideStats`` for one side."""
    stats = SideStats(source=source)
    for item in items:
        if item.instruction_key is not None:
            stats.instructions[item.instruction_key] += 1
        if item.data_path_key is not None:
            stats.data_paths[item.data_path_key] += item.bytes
        if item.component is not None:
            stats.components[item.component] += item.duration_us
        if item.unmapped_label is not None:
            stats.unmapped[item.unmapped_label] += 1
    return stats


# --------------------------------------------------------------------------- #
# Layer 3: diff reporter
# --------------------------------------------------------------------------- #
@dataclass
class DiffRow:
    key: str
    camodel: float
    tilesim: float
    delta: float
    status: str
    note: str = ""


@dataclass
class DiffReport:
    instructions: list[DiffRow]
    data_paths: list[DiffRow]
    components: list[DiffRow]
    camodel_unmapped: dict[str, int]
    tilesim_unmapped: dict[str, int]

    @property
    def all_rows(self) -> list[DiffRow]:
        return [*self.instructions, *self.data_paths, *self.components]


def _classify(key: str, ca: float, ts: float, known: set[str]) -> str:
    if key in known:
        return "known_gap"
    if ca == 0 and ts != 0:
        return "tilesim_only"
    if ts == 0 and ca != 0:
        return "camodel_only"
    return "matched" if ca == ts else "mismatch"


def _make_rows(
    ca: dict[str, float],
    ts: dict[str, float],
    known: set[str],
) -> list[DiffRow]:
    rows: list[DiffRow] = []
    for key in sorted(set(ca) | set(ts)):
        c = float(ca.get(key, 0.0))
        t = float(ts.get(key, 0.0))
        rows.append(
            DiffRow(
                key=key,
                camodel=c,
                tilesim=t,
                delta=t - c,
                status=_classify(key, c, t, known),
            )
        )
    return rows


def build_diff(camodel: SideStats, tilesim: SideStats, cfg: dict[str, Any]) -> DiffReport:
    """Build the aligned diff report from two ``SideStats``."""
    gaps = cfg.get("known_gaps", {}) or {}
    instr_gaps = set(gaps.get("instructions", []) or [])
    path_gaps = set(gaps.get("data_paths", []) or [])
    return DiffReport(
        instructions=_make_rows(camodel.instructions, tilesim.instructions, instr_gaps),
        data_paths=_make_rows(camodel.data_paths, tilesim.data_paths, path_gaps),
        # Time is informational in v1: only component totals, overlap unknown.
        components=[
            DiffRow(
                key=k,
                camodel=float(camodel.components.get(k, 0.0)),
                tilesim=float(tilesim.components.get(k, 0.0)),
                delta=float(tilesim.components.get(k, 0.0)) - float(camodel.components.get(k, 0.0)),
                status="unknown",
                note="overlap/non-overlap not computed in v1",
            )
            for k in sorted(set(camodel.components) | set(tilesim.components))
        ],
        camodel_unmapped=dict(camodel.unmapped),
        tilesim_unmapped=dict(tilesim.unmapped),
    )


def _fmt_int(value: float) -> str:
    return f"{int(round(value)):,}"


def render_markdown(report: DiffReport) -> str:
    """Render the diff report as GitHub-flavored markdown."""
    lines: list[str] = []
    lines.append("# CAModel vs TileSim trace diff\n")

    lines.append("## Instruction count\n")
    lines.append("| instruction | camodel | tilesim | delta | status |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    if report.instructions:
        for row in report.instructions:
            lines.append(
                f"| {row.key} | {_fmt_int(row.camodel)} | {_fmt_int(row.tilesim)} "
                f"| {_fmt_int(row.delta)} | {row.status} |"
            )
    else:
        lines.append("| _(none)_ | | | | |")

    lines.append("\n## Data transfer (bytes)\n")
    lines.append("| path | camodel | tilesim | delta | status |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    if report.data_paths:
        for row in report.data_paths:
            lines.append(
                f"| {row.key} | {_fmt_int(row.camodel)} | {_fmt_int(row.tilesim)} "
                f"| {_fmt_int(row.delta)} | {row.status} |"
            )
    else:
        lines.append("| _(none)_ | | | | |")

    lines.append("\n## Time summary (us)\n")
    lines.append("| component | camodel | tilesim | delta | overlap |")
    lines.append("| --- | ---: | ---: | ---: | --- |")
    if report.components:
        for row in report.components:
            lines.append(
                f"| {row.key} | {row.camodel:.4f} | {row.tilesim:.4f} "
                f"| {row.delta:.4f} | unknown |"
            )
    else:
        lines.append("| _(none)_ | | | | |")

    for label, unmapped in (("CAModel", report.camodel_unmapped), ("TileSim", report.tilesim_unmapped)):
        if not unmapped:
            continue
        lines.append(f"\n## Unmapped {label} events (not counted)\n")
        lines.append("| event | count |")
        lines.append("| --- | ---: |")
        for label_key in sorted(unmapped):
            lines.append(f"| {label_key} | {_fmt_int(unmapped[label_key])} |")
    return "\n".join(lines) + "\n"


def render_csv(report: DiffReport) -> str:
    """Render the diff report as CSV (one row per metric, ``table`` column)."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["table", "key", "camodel", "tilesim", "delta", "status", "note"])
    for row in report.instructions:
        writer.writerow(["instruction", row.key, row.camodel, row.tilesim, row.delta, row.status, row.note])
    for row in report.data_paths:
        writer.writerow(["data_path", row.key, row.camodel, row.tilesim, row.delta, row.status, row.note])
    for row in report.components:
        writer.writerow(["component", row.key, row.camodel, row.tilesim, row.delta, row.status, row.note])
    for label, unmapped in (("camodel", report.camodel_unmapped), ("tilesim", report.tilesim_unmapped)):
        for label_key, count in sorted(unmapped.items()):
            writer.writerow(["unmapped", f"{label}:{label_key}", count, "", "", "", ""])
    return buf.getvalue()


# --------------------------------------------------------------------------- #
# Orchestration + CLI
# --------------------------------------------------------------------------- #
def compare(
    camodel_trace: Any,
    tilesim_trace: dict[str, Any],
    cfg: dict[str, Any],
) -> DiffReport:
    """End-to-end: parse + aggregate + diff both sides."""
    ca_stats = aggregate(parse_camodel(camodel_trace, cfg), "camodel")
    ts_stats = aggregate(parse_tilesim(tilesim_trace, cfg), "tilesim")
    return build_diff(ca_stats, ts_stats, cfg)


def _load_trace(path: str | Path) -> Any:
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f)


def _status_summary(report: DiffReport) -> str:
    counts: dict[str, int] = defaultdict(int)
    for row in (*report.instructions, *report.data_paths):
        counts[row.status] += 1
    parts = [f"{status}={n}" for status, n in sorted(counts.items())]
    return ", ".join(parts) if parts else "no rows"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Diff a CAModel(msprof) trace against a TileSim trace."
    )
    parser.add_argument("--camodel-trace", required=True, help="Path to CAModel trace.json (Chrome format).")
    parser.add_argument("--tilesim-trace", required=True, help="Path to TileSim tilesim_trace.json.")
    parser.add_argument(
        "--mapping-config",
        required=True,
        help="YAML registry mapping op/resource/path to normalized keys.",
    )
    parser.add_argument("--out", help="Output file (defaults to stdout).")
    parser.add_argument(
        "--format",
        choices=("markdown", "csv"),
        default="markdown",
        help="Output format (default: markdown).",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.mapping_config)
    report = compare(_load_trace(args.camodel_trace), _load_trace(args.tilesim_trace), cfg)
    rendered = render_markdown(report) if args.format == "markdown" else render_csv(report)

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    print(
        f"[compare_traces] instruction+data rows: {_status_summary(report)} | "
        f"unmapped camodel={len(report.camodel_unmapped)} tilesim={len(report.tilesim_unmapped)}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
