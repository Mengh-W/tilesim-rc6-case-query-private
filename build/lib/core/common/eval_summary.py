# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

from typing import Any

from core.pipeline.basic_operator import OperatorResult


# Display label -> OperatorResult field.
# Ordered to mirror the AIC/AIV pipeline so the table reads top-to-bottom.
_COMPONENT_FIELDS: tuple[tuple[str, str, str], ...] = (
    ("AIC total", "aic", "aic_time"),
    ("CUBE", "aic_cube", "aic_cube_time"),
    ("AIC_MTE1", "aic_mte1", "aic_mte1_time"),
    ("AIC_MTE2", "aic_mte2", "aic_mte2_time"),
    ("AIC_FIXPIPE", "aic_fixpipe", "aic_fixpipe_time"),
    ("AIV total", "aiv", "aiv_time"),
    ("VEC", "aiv_vec", "aiv_vec_time"),
    ("AIV_MTE2", "aiv_mte2", "aiv_mte2_time"),
    ("AIV_MTE3", "aiv_mte3", "aiv_mte3_time"),
)


def build_eval_summary(
    result: OperatorResult,
    *,
    channel_head: int = 8,
    channel_tail: int = 4,
) -> dict[str, Any]:
    """构建eval summary相关内容。"""
    tuning = result.tuning_result or {}
    event_summary = tuning.get("event_summary", {}) or {}
    transfer_summary = tuning.get("data_transfer_summary", {}) or {}

    component_latency = _component_latency(result)

    channel_actions = tuning.get("channel_actions", []) or []
    data_transfer = result.data_transfer or {}
    data_transfer_total = sum(data_transfer.values())
    return {
        "e2e_latency_us": float(result.latency or 0.0),
        "event_count": event_summary.get("event_count", len(result.trace or [])),
        "component_latency_us": component_latency,
        "op_counts": dict(event_summary.get("op_counts", {}) or {}),
        "op_durations_us": dict(event_summary.get("op_durations", {}) or {}),
        "predecessor_counts_by_kind": dict(event_summary.get("predecessor_counts", {}) or {}),
        "resource_event_counts": dict(event_summary.get("resource_event_counts", {}) or {}),
        "data_transfer_by_path_bytes": dict(data_transfer),
        "data_transfer_total_bytes": float(data_transfer_total),
        "small_pkt_transfer_by_path_bytes": dict(result.small_pkt_transfer or {}),
        "data_transfer_by_op_bytes": dict(transfer_summary.get("by_op", {}) or {}),
        "resource_busy_time_us": dict(result.resource_busy_time or tuning.get("resource_busy_time", {}) or {}),
        "resource_utilization": {
            resource: busy / result.latency if result.latency > 0 else 0.0
            for resource, busy in (result.resource_busy_time or tuning.get("resource_busy_time", {}) or {}).items()
        },
        "aic_cycles": int(getattr(result, "aic_cycles", 0) or 0),
        "aiv_cycles": int(getattr(result, "aiv_cycles", 0) or 0),
        "channel_timeline_head": list(channel_actions[:channel_head]),
        "channel_timeline_tail": list(channel_actions[-channel_tail:]) if channel_tail else [],
        "policy": (tuning.get("schedule") or {}).get("policy", tuning.get("policy")),
        "core_mapping": (tuning.get("schedule") or {}).get("core_mapping", tuning.get("core_mapping")),
    }


def format_eval_summary(
    result: OperatorResult,
    *,
    top_k: int = 20,
    channel_head: int = 8,
    channel_tail: int = 4,
) -> str:
    """格式化eval summary相关内容。"""
    s = build_eval_summary(result, channel_head=channel_head, channel_tail=channel_tail)
    lines: list[str] = []

    lines.append("== E2E ==")
    lines.append(f"  latency          {_fmt_us(s['e2e_latency_us'])}")
    lines.append(f"  event_count      {s['event_count']}")
    lines.append(f"  policy           {s['policy']}")
    lines.append(f"  core_mapping     {s['core_mapping']}")

    lines.append("")
    lines.append("== Component latency (us) ==")
    lines.extend(_kv_table((label, _fmt_us(value)) for label, value in s["component_latency_us"].items()))
    lines.append(f"  cycles AIC={s['aic_cycles']}  AIV={s['aiv_cycles']}")

    lines.append("")
    lines.append("== Op count (top {n}) ==".format(n=top_k))
    lines.extend(_count_table(s["op_counts"], s["op_durations_us"], top_k=top_k))

    lines.append("")
    lines.append("== Data transfer by path (bytes) ==")
    lines.extend(_value_table(s["data_transfer_by_path_bytes"], _fmt_bytes))
    lines.append(f"  total            {_fmt_bytes(s['data_transfer_total_bytes'])}")

    by_op = s["data_transfer_by_op_bytes"]
    if by_op:
        lines.append("")
        lines.append("== Data transfer by op (bytes) ==")
        lines.extend(_nested_table(by_op, _fmt_bytes, top_k=top_k))

    small = s["small_pkt_transfer_by_path_bytes"]
    if small:
        lines.append("")
        lines.append("== Small-pkt transfer by path (bytes) ==")
        lines.extend(_value_table(small, _fmt_bytes))

    preds = s["predecessor_counts_by_kind"]
    if preds:
        lines.append("")
        lines.append("== Predecessor count by kind ==")
        lines.extend(_value_table(preds, str))

    busy = s["resource_busy_time_us"]
    util = s["resource_utilization"]
    if busy:
        lines.append("")
        lines.append("== Resource busy (us) / utilization ==")
        rows = [
            (resource, _fmt_us(busy.get(resource, 0.0)), _fmt_pct(util.get(resource, 0.0)))
            for resource in _sorted_keys(busy)
        ]
        lines.extend(_table(("resource", "busy_us", "util"), rows))

    head = s["channel_timeline_head"]
    tail = s["channel_timeline_tail"]
    if head or tail:
        lines.append("")
        lines.append("== Channel timeline (head/tail) ==")
        lines.append("  head:")
        lines.extend(_channel_lines(head))
        if tail:
            lines.append("  tail:")
            lines.extend(_channel_lines(tail))

    return "\n".join(lines)


def print_eval_summary(
    result: OperatorResult,
    *,
    top_k: int = 20,
    channel_head: int = 8,
    channel_tail: int = 4,
) -> str:
    """处理 `print_eval_summary` 的职责。"""
    text = format_eval_summary(result, top_k=top_k, channel_head=channel_head, channel_tail=channel_tail)
    print(text)
    return text


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _component_latency(result: OperatorResult) -> dict[str, float]:
    """处理 `_component_latency` 的职责。"""
    values: dict[str, float] = {}
    for label, tuning_key, field_name in _COMPONENT_FIELDS:
        value = getattr(result, field_name, 0.0)
        values[label] = float(value or 0.0)
    return values


def _sorted_keys(mapping: dict[str, Any]) -> list[str]:
    """处理 `_sorted_keys` 的职责。"""
    return sorted(mapping.keys(), key=lambda k: str(k))


def _fmt_us(value: float) -> str:
    """处理 `_fmt_us` 的职责。"""
    return f"{float(value or 0.0):.4f}"


def _fmt_bytes(value: float) -> str:
    """处理 `_fmt_bytes` 的职责。"""
    return f"{int(round(float(value or 0))):,}"


def _fmt_pct(value: float) -> str:
    """处理 `_fmt_pct` 的职责。"""
    return f"{float(value or 0.0) * 100:.2f}%"


def _kv_table(rows):
    """处理 `_kv_table` 的职责。"""
    if not rows:
        return ["  (none)"]
    rows = list(rows)
    width = max(len(str(label)) for label, _ in rows)
    return [f"  {label:<{width}}  {value}" for label, value in rows]


def _table(headers, rows):
    """处理 `_table` 的职责。"""
    rows = list(rows)
    widths = [len(h) for h in headers]
    str_rows = [[str(cell) for cell in row] for row in rows]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    header_line = "  " + "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    body = [
        "  " + "  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row))
        for row in str_rows
    ]
    if not body:
        body = ["  (none)"]
    return [header_line, *body]


def _count_table(counts, durations, *, top_k):
    """处理 `_count_table` 的职责。"""
    if not counts:
        return ["  (none)"]
    total = sum(counts.values()) or 1
    rows = []
    for op in _sorted_keys(counts):
        rows.append((op, counts[op], _fmt_us(durations.get(op, 0.0)), f"{counts[op] / total * 100:.1f}%"))
    rows.sort(key=lambda r: r[2], reverse=True)
    return _table(("op", "count", "dur_us", "share"), rows[:top_k])


def _value_table(mapping, fmt):
    """处理 `_value_table` 的职责。"""
    if not mapping:
        return ["  (none)"]
    rows = [(key, fmt(mapping[key])) for key in _sorted_keys(mapping)]
    rows.sort(key=lambda r: r[1], reverse=True)
    return _table(("name", "value"), rows)


def _nested_table(mapping, fmt, *, top_k):
    """处理 `_nested_table` 的职责。"""
    if not mapping:
        return ["  (none)"]
    lines: list[str] = []
    for outer in _sorted_keys(mapping)[:top_k]:
        inner = mapping[outer] or {}
        lines.append(f"  {outer}")
        if not inner:
            lines.append("    (none)")
            continue
        inner_rows = sorted(inner.items(), key=lambda kv: kv[1], reverse=True)
        for path, value in inner_rows:
            lines.append(f"    {path:<20}  {fmt(value)}")
    return lines


def _channel_lines(entries):
    """处理 `_channel_lines` 的职责。"""
    if not entries:
        return ["  (none)"]
    lines = []
    for entry in entries:
        action = entry.get("action")
        channel = entry.get("channel")
        token = entry.get("token")
        subtask = entry.get("subtask_id")
        time = entry.get("time")
        lines.append(
            f"    [{action}] {channel} token={token} subtask={subtask}"
            + (f" t={_fmt_us(time)}" if time is not None else "")
        )
    return lines
