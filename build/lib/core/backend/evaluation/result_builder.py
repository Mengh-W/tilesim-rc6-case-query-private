"""提供当前模块的相关实现。"""

from __future__ import annotations

from typing import Any

from core.backend.evaluation.component_metrics import summarize_aiv_lanes
from core.common.entity import CoreUnit
from core.performance_analysis.small_packet_collection import build_report
from core.pipeline.basic_operator import OperatorResult


def build_operator_result(evaluator, order: list[str], channel_actions: list[dict], execution_plan) -> OperatorResult:
    """构建operator result相关内容。"""
    result = OperatorResult()
    result.latency = evaluator._max_end
    for unit, unit_duration in evaluator._component_time_agg.items():
        add_component_time(result, unit, unit_duration)
    result.data_transfer = dict(evaluator._data_transfer_agg)
    result.small_pkt_transfer = dict(evaluator._small_pkt_agg)
    if evaluator.collect_small_packets:
        result.tuning_result["small_packets"] = build_report(evaluator)
    result.aic_cycles = evaluator._aic_cycles
    result.aiv_cycles = evaluator._aiv_cycles
    result.trace = evaluator._trace_records if evaluator.retain_trace else []

    costmodel_fallbacks = summarize_costmodel_records(evaluator._costmodel_fallbacks)
    costmodel_placeholders = summarize_costmodel_records(evaluator._costmodel_placeholders)
    costmodel_status = summarize_costmodel_records(evaluator._costmodel_status_records)
    execution_plan = execution_plan or evaluator.execution_plan
    schedule = {
        "subtask_order": order,
        "policy": execution_plan.metadata.get("policy", "ExecutionPlanReplay"),
        "core_mapping": execution_plan.metadata.get("core_mapping", "execution_plan"),
    }
    result.tuning_result["schedule"] = schedule
    if evaluator.collect_debug_timeline:
        schedule["subtask_edges"] = evaluator._subtask_edges()
    result.tuning_result["channel_actions"] = channel_actions or []
    result.tuning_result["event_summary"] = {
        "event_count": evaluator._event_count,
        "op_counts": dict(evaluator._op_counts),
        "op_durations": dict(evaluator._op_durations),
        "predecessor_counts": dict(evaluator._predecessor_counts),
        "resource_event_counts": dict(evaluator._resource_event_counts),
    }
    result.tuning_result["data_transfer_summary"] = {
        "by_op": {op: dict(paths) for op, paths in evaluator._op_data_transfer.items()},
    }
    result.resource_busy_time = dict(evaluator._resource_busy)
    if evaluator.collect_pipe_utilization:
        result.pipe_utilization = build_pipe_utilization_rows(evaluator._pipe_stats, result.latency)
        result.tuning_result["aiv_lane_comparison"] = summarize_aiv_lanes(result.pipe_utilization)

    diagnostics = {
        "costmodel": {
            "status": costmodel_status,
            "fallbacks": costmodel_fallbacks,
            "placeholders": costmodel_placeholders,
            "non_real_status_count": sum(
                1 for item in costmodel_status if item.get("status") not in {None, "mainline"}
            ),
        }
    }
    if evaluator._cache_tracker is not None:
        diagnostics["cache"] = {
            "summary": evaluator._cache_tracker.summary(),
            "timeline": evaluator._cache_tracker.timeline(),
        }
    if evaluator._fast_mode_metadata:
        diagnostics["fast_mode"] = dict(evaluator._fast_mode_metadata)
    result._diagnostics = diagnostics
    result.tuning_result["diagnostics"] = {
        "costmodel": {"non_real_status_count": diagnostics["costmodel"]["non_real_status_count"]}
    }
    return result


def build_pipe_utilization_rows(pipe_stats: dict, latency: float) -> list[dict[str, Any]]:
    """构建pipe utilization rows相关内容。"""
    rows: list[dict[str, Any]] = []
    for key in sorted(pipe_stats, key=lambda item: (item[0] if item[0] is not None else 999, item[1], item[2] or 0)):
        stats = pipe_stats[key]
        start = stats["active_start"] if stats["active_start"] is not None else 0.0
        end = stats["active_end"] if stats["active_end"] is not None else start
        active_time = max(0.0, end - start)
        busy = sum((stats.get("pipe_busy_us") or {}).values())
        rows.append({
            **stats,
            "active_start": start,
            "active_end": end,
            "active_time": active_time,
            "idle_time": max(0.0, active_time - busy),
            "utilization": busy / latency if latency > 0 else 0.0,
        })
    return rows


def summarize_costmodel_records(records: list[dict]) -> list[dict]:
    """处理 `summarize_costmodel_records` 的职责。"""
    grouped: dict[tuple, dict[str, Any]] = {}
    fields = (
        "tileop", "requested_suite", "used_suite", "arch", "version", "status",
        "status_reason", "placeholder", "fallback", "reason",
    )
    for record in records:
        key = tuple(record.get(field) for field in fields)
        item = grouped.get(key)
        if item is None:
            item = {field: record.get(field) for field in fields if field in record}
            item["count"] = 0
            item["sample_event_id"] = record.get("event_id")
            item["sample_subtask_id"] = record.get("subtask_id")
            grouped[key] = item
        item["count"] += 1
    return list(grouped.values())


def add_component_time(result: OperatorResult, unit: CoreUnit, duration: float) -> None:
    """添加component time相关内容。"""
    if unit.core_type.desc == "AIC":
        result.aic_time += duration
        if unit == CoreUnit.CUBE:
            result.aic_cube_time += duration
        elif unit == CoreUnit.AIC_MTE1:
            result.aic_mte1_time += duration
        elif unit == CoreUnit.AIC_MTE2:
            result.aic_mte2_time += duration
        elif unit == CoreUnit.AIC_FIXPIPE:
            result.aic_fixpipe_time += duration
    elif unit.core_type.desc == "AIV":
        result.aiv_time += duration
        if unit == CoreUnit.VEC:
            result.aiv_vec_time += duration
        elif unit == CoreUnit.AIV_MTE2:
            result.aiv_mte2_time += duration
        elif unit == CoreUnit.AIV_MTE3:
            result.aiv_mte3_time += duration
