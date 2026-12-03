# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from core.common.eval_summary import build_eval_summary
from core.common.output_path import get_op_output_path
from core.pipeline.basic_operator import OperatorResult


AIC_PIPE_ORDER = {
    "aic_mte2": 0,
    "aic_mte1": 1,
    "cube": 2,
    "aic_fixpipe": 3,
}
AIV_PIPE_ORDER = {
    "aiv_mte2": 0,
    "vec": 1,
    "aiv_mte3": 2,
}

#: Schema version for the stable TileSim trace JSON (see ``write_tilesim_trace``).
TILESIM_TRACE_SCHEMA_VERSION = 3


def operator_result_to_chrome_trace(result: OperatorResult, op_name: str = "TileSim") -> dict[str, Any]:
    """处理 `operator_result_to_chrome_trace` 的职责。"""
    raw_events = result.trace or []
    resource_info = _resource_info(raw_events)
    resource_events = _resource_events(raw_events)
    resource_to_process_thread = _resource_to_process_thread(resource_events, resource_info)

    trace_events: list[dict[str, Any]] = []
    for cv_group, pid in _cv_group_to_pid(resource_events, resource_info).items():
        trace_events.append({
            "name": "process_name",
            "ph": "M",
            "pid": pid,
            "tid": 0,
            "args": {"name": _process_display_name(op_name, cv_group)},
        })
    for resource, (pid, tid) in resource_to_process_thread.items():
        event = resource_info[resource]
        trace_events.append({
            "name": "thread_name",
            "ph": "M",
            "pid": pid,
            "tid": tid,
            "args": {"name": _resource_display_name(resource, event)},
        })

    for event in raw_events:
        resource = event.get("resource_id") or "unknown"
        pid, tid = resource_to_process_thread[resource]
        trace_events.append({
            "name": _event_name(event),
            "cat": event.get("resource") or event.get("op") or "tileop",
            "ph": "X",
            "pid": pid,
            "tid": tid,
            "ts": float(event.get("start") or 0.0),
            "dur": float(event.get("duration") or _duration(event)),
            "args": _event_args(event),
        })
    trace_events.extend(_flow_events(raw_events, resource_to_process_thread))

    return {
        "traceEvents": trace_events,
        "displayTimeUnit": "us",
        "metadata": {
            "op_name": op_name,
            "latency_us": result.latency,
            "event_count": len(raw_events),
        },
    }


def _resource_events(events: list[dict[str, Any]]) -> list[str]:
    """处理 `_resource_events` 的职责。"""
    resource_info = _resource_info(events)
    return sorted(resource_info, key=lambda resource: _resource_sort_key(resource, resource_info[resource]))


def _resource_info(events: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """处理 `_resource_info` 的职责。"""
    resource_info: dict[str, dict[str, Any]] = {}
    for event in events:
        resource_id = event.get("resource_id") or "unknown"
        resource_info.setdefault(resource_id, event)
    return resource_info


def _cv_group_to_pid(resource_events: list[str], resource_info: dict[str, dict[str, Any]]) -> dict[int, int]:
    """处理 `_cv_group_to_pid` 的职责。"""
    cv_groups = sorted({_sort_int(resource_info[resource].get("cv_group")) for resource in resource_events})
    return {cv_group: idx for idx, cv_group in enumerate(cv_groups)}


def _resource_to_process_thread(
    resource_events: list[str],
    resource_info: dict[str, dict[str, Any]],
) -> dict[str, tuple[int, int]]:
    """处理 `_resource_to_process_thread` 的职责。"""
    cv_group_to_pid = _cv_group_to_pid(resource_events, resource_info)
    next_tid_by_pid: dict[int, int] = {}
    resource_to_process_thread: dict[str, tuple[int, int]] = {}
    for resource in resource_events:
        cv_group = _sort_int(resource_info[resource].get("cv_group"))
        pid = cv_group_to_pid[cv_group]
        tid = next_tid_by_pid.get(pid, 0)
        resource_to_process_thread[resource] = (pid, tid)
        next_tid_by_pid[pid] = tid + 1
    return resource_to_process_thread


def _process_display_name(op_name: str, cv_group: int) -> str:
    """处理 `_process_display_name` 的职责。"""
    cv_name = "CV?" if cv_group == 999 else f"CV{cv_group}"
    return f"{op_name} / {cv_name}"


def _resource_display_name(resource_id: str, event: dict[str, Any]) -> str:
    """处理 `_resource_display_name` 的职责。"""
    resource = event.get("resource") or _parse_resource(resource_id)
    lane = event.get("lane")
    pipe_name = _pipe_display_name(resource)
    if resource in AIC_PIPE_ORDER:
        return f"[AIC] {pipe_name}"
    if resource in AIV_PIPE_ORDER:
        return f"[AIV{_display_int(lane)}] {pipe_name}"
    return resource_id


def _pipe_display_name(resource: str) -> str:
    """处理 `_pipe_display_name` 的职责。"""
    if resource == "cube":
        return "CUBE"
    if resource == "vec":
        return "VEC"
    return resource.removeprefix("aic_").removeprefix("aiv_").upper()


def _flow_events(events: list[dict[str, Any]], resource_to_process_thread: dict[str, tuple[int, int]]) -> list[dict[str, Any]]:
    """处理 `_flow_events` 的职责。"""
    event_by_id = {event.get("event_id"): event for event in events}
    flow_events: list[dict[str, Any]] = []
    flow_id = 0
    for event in events:
        for predecessor in event.get("predecessors") or []:
            pred_event = event_by_id.get(predecessor.get("event_id"))
            if pred_event is None:
                continue
            pred_resource = pred_event.get("resource_id") or "unknown"
            event_resource = event.get("resource_id") or "unknown"
            if pred_resource not in resource_to_process_thread or event_resource not in resource_to_process_thread:
                continue
            pred_pid, pred_tid = resource_to_process_thread[pred_resource]
            event_pid, event_tid = resource_to_process_thread[event_resource]
            kind = predecessor.get("kind") or "dependency"
            name = f"dep:{kind}"
            args = {
                "kind": kind,
                "reason": predecessor.get("reason"),
                "from_event_id": pred_event.get("event_id"),
                "from": _event_name(pred_event),
                "to_event_id": event.get("event_id"),
                "to": _event_name(event),
            }
            flow_events.append({
                "name": name,
                "cat": "dependency",
                "ph": "s",
                "id": flow_id,
                "pid": pred_pid,
                "tid": pred_tid,
                "ts": float(pred_event.get("end") or 0.0),
                "args": args,
            })
            flow_events.append({
                "name": name,
                "cat": "dependency",
                "ph": "f",
                "bp": "e",
                "id": flow_id,
                "pid": event_pid,
                "tid": event_tid,
                "ts": float(event.get("start") or 0.0),
                "args": args,
            })
            flow_id += 1
    return flow_events


def _resource_sort_key(resource_id: str, event: dict[str, Any]) -> tuple:
    """处理 `_resource_sort_key` 的职责。"""
    cv_group = _sort_int(event.get("cv_group"))
    resource = event.get("resource") or _parse_resource(resource_id)
    lane = event.get("lane")
    if resource in AIC_PIPE_ORDER:
        return cv_group, 0, 0, AIC_PIPE_ORDER[resource], resource_id
    if resource in AIV_PIPE_ORDER:
        return cv_group, 1, _sort_int(lane), AIV_PIPE_ORDER[resource], resource_id
    return cv_group, 2, _sort_int(lane), 999, resource_id


def _parse_resource(resource_id: str) -> str:
    """解析resource相关内容。"""
    return resource_id.split(":", 1)[0] if resource_id else "unknown"


def _sort_int(value: Any) -> int:
    """处理 `_sort_int` 的职责。"""
    if value is None:
        return 999
    try:
        return int(value)
    except (TypeError, ValueError):
        return 999


def _display_int(value: Any) -> str:
    """处理 `_display_int` 的职责。"""
    sorted_value = _sort_int(value)
    return "?" if sorted_value == 999 else str(sorted_value)


def write_chrome_trace(result: OperatorResult, op_name: str, path: str | Path | None = None) -> Path:
    """处理 `write_chrome_trace` 的职责。"""
    trace_path = Path(path) if path is not None else get_op_output_path(op_name, "trace.json")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(operator_result_to_chrome_trace(result, op_name), f, indent=2, ensure_ascii=False)
    return trace_path


def operator_result_to_tilesim_trace(result: OperatorResult, op_name: str = "TileSim") -> dict[str, Any]:
    """处理 `operator_result_to_tilesim_trace` 的职责。"""
    summary = build_eval_summary(result)
    return {
        "schema_version": TILESIM_TRACE_SCHEMA_VERSION,
        "op_name": op_name,
        "latency_us": float(result.latency or 0.0),
        "metadata": {
            "op_name": op_name,
            "schema_version": TILESIM_TRACE_SCHEMA_VERSION,
            "latency_us": float(result.latency or 0.0),
            "event_count": summary["event_count"],
            "component_latency_us": summary["component_latency_us"],
            "aic_cycles": summary["aic_cycles"],
            "aiv_cycles": summary["aiv_cycles"],
        },
        "events": list(result.trace or []),
        "summary": summary,
        "tuning_result": dict(result.tuning_result or {}),
    }


def write_tilesim_trace(result: OperatorResult, op_name: str, path: str | Path | None = None) -> Path:
    """处理 `write_tilesim_trace` 的职责。"""
    trace_path = Path(path) if path is not None else get_op_output_path(op_name, "tilesim_trace.json")
    trace_path.parent.mkdir(parents=True, exist_ok=True)
    with open(trace_path, "w", encoding="utf-8") as f:
        json.dump(operator_result_to_tilesim_trace(result, op_name), f, indent=2, ensure_ascii=False)
    return trace_path


def load_tilesim_trace(path: str | Path) -> dict[str, Any]:
    """加载tilesim trace相关内容。"""
    with open(Path(path), encoding="utf-8") as f:
        return json.load(f)


def _event_name(event: dict[str, Any]) -> str:
    """处理 `_event_name` 的职责。"""
    task = event.get("task_id")
    op = event.get("op") or "op"
    role = event.get("pipeline_role")
    if role:
        return f"{task}.{role}" if task else str(role)
    return f"{task}.{op}" if task else str(op)


def _duration(event: dict[str, Any]) -> float:
    """处理 `_duration` 的职责。"""
    return float(event.get("end") or 0.0) - float(event.get("start") or 0.0)


def _event_args(event: dict[str, Any]) -> dict[str, Any]:
    """处理 `_event_args` 的职责。"""
    keys = [
        "event_id",
        "task_id",
        "subtask_id",
        "op",
        "cycles",
        "duration_model_key",
        "resource",
        "resource_id",
        "cv_group",
        "lane",
        "physical_core",
        "pipeline_stage",
        "pipeline_role",
        "workspace",
        "workspace_slot",
        "unit_latency",
        "data_transfer",
        "small_pkt_transfer",
        "predecessors",
    ]
    return {key: event.get(key) for key in keys if event.get(key) is not None}
