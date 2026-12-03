# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

from typing import Any

from core.backend.evaluation.event_builder import STATE_SYNC_OPCODES
from core.performance_analysis.small_packet_collection import record

from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.event_view import Event, EventTiming, ResourceId


def _record_event(self, event: Event):
    # --- scheduler-internal trackers (resource serialization / sync / region hazards) ---
    """记录event相关内容。"""
    if event.resource is not None:
        self._last_by_resource[event.resource] = event.id
    for region in event.reads:
        self._register_read(region, event.id)
    for region in event.writes:
        self._register_write(region, event.id)
    if event.subtask_id is not None:
        self._last_event_by_subtask[event.subtask_id] = event.id
        cur = self._subtask_max_end_event.get(event.subtask_id)
        if cur is None or self._timings[event.id].end >= self._timings[cur].end:
            self._subtask_max_end_event[event.subtask_id] = event.id
        if event.attrs.get('hivm_cross_sync_managed'):
            pass  # Directed FIFO tokens and destination fences are owned by the MIX executor.
        elif self._is_pipe_sync(event):
            if event.op_code == TileOpCode.SET_FLAG:
                self._hivm_local_flags[self._hivm_flag_key(event)] = event.id
            elif event.op_code == TileOpCode.WAIT_FLAG:
                self._hivm_pipe_fences[(event.subtask_id, event.attrs.get("dst_unit"))] = event.id
            elif event.op_code == TileOpCode.BARRIER:
                for unit in event.attrs.get("barrier_units") or []:
                    self._hivm_pipe_fences[(event.subtask_id, unit)] = event.id
        elif event.op_code in {TileOpCode.BARRIER, TileOpCode.SYNC_ALL, TileOpCode.WAIT_FLAG} | STATE_SYNC_OPCODES:
            self._last_sync_by_subtask[event.subtask_id] = event.id
    if event.op_code == TileOpCode.SET_FLAG and event.attrs.get("flag_id") is not None:
        self._flag_events[str(event.attrs["flag_id"])] = event.id
    # --- F4: incremental result aggregation (replaces end-of-run pass over _events) ---
    timing = self._timings[event.id]
    self._accumulate_result(event, timing)
    if self._current_profile_events is not None:
        self._current_profile_events.append((event, timing))
    if self.retain_trace:
        self._trace_records.append(self._trace_row(event, timing))
        if "_l2_accesses" in event.attrs:
            self._trace_records[-1]["l2_cache"] = event.attrs["_l2_accesses"]
    if self.retain_events:
        self._events.append(event)   # opt-in: only tests/unit inspection need full Event objects

def _accumulate_result(self, event: Event, timing: EventTiming) -> None:
    """处理 `_accumulate_result` 的职责。"""
    if self.collect_small_packets:
        record(self, event, timing)
    duration = timing.duration
    op_name = event.op_code.value
    self._event_count += 1
    self._max_end = max(self._max_end, timing.end)
    self._op_counts[op_name] = self._op_counts.get(op_name, 0) + 1
    self._op_durations[op_name] = self._op_durations.get(op_name, 0.0) + duration
    unit_latency = event.attrs.get("_unit_latency") or {}
    if unit_latency:
        for unit, unit_duration in unit_latency.items():
            self._component_time_agg[unit] = self._component_time_agg.get(unit, 0.0) + unit_duration
    elif event.resource is not None:
        self._component_time_agg[event.resource.unit] = self._component_time_agg.get(event.resource.unit, 0.0) + duration
    resource_key = self._resource_key(event.resource)
    if resource_key is not None:
        self._resource_busy[resource_key] = self._resource_busy.get(resource_key, 0.0) + duration
        self._resource_event_counts[resource_key] = self._resource_event_counts.get(resource_key, 0) + 1
        if self.collect_pipe_utilization:
            self._accumulate_pipe_stats(event, timing, unit_latency)
    for path, data_size in (event.attrs.get("_data_transfer") or {}).items():
        name = f"{path[0].name}_2_{path[1].name}"
        self._data_transfer_agg[name] = self._data_transfer_agg.get(name, 0) + data_size
        op_paths = self._op_data_transfer.setdefault(op_name, {})
        op_paths[name] = op_paths.get(name, 0) + data_size
    for path, data_size in (event.attrs.get("_small_pkt_transfer") or {}).items():
        name = f"{path[0].name}_2_{path[1].name}"
        self._small_pkt_agg[name] = self._small_pkt_agg.get(name, 0) + data_size
    if event.resource is not None:
        cycles = round(event.attrs.get("_cycles") or 0)
        if event.resource.unit.core_type.desc == "AIC":
            self._aic_cycles += cycles
        elif event.resource.unit.core_type.desc == "AIV":
            self._aiv_cycles += cycles
    for pred in event.predecessors:
        self._predecessor_counts[pred.kind.value] = self._predecessor_counts.get(pred.kind.value, 0) + 1
    costmodel_info = event.attrs.get("_costmodel") or {}
    status = costmodel_info.get("status")
    if status and status != "real":
        self._costmodel_status_records.append(dict(costmodel_info, event_id=event.id, subtask_id=event.subtask_id))
    if costmodel_info.get("fallback"):
        self._costmodel_fallbacks.append(dict(costmodel_info, event_id=event.id, subtask_id=event.subtask_id))
    if costmodel_info.get("placeholder"):
        self._costmodel_placeholders.append(dict(costmodel_info, event_id=event.id, subtask_id=event.subtask_id))
    if self.collect_debug_timeline and event.subtask_id is not None:
        bounds = self._subtask_bounds.get(event.subtask_id)
        if bounds is None:
            self._subtask_bounds[event.subtask_id] = [timing.start, timing.end, 1]
        else:
            if timing.start < bounds[0]:
                bounds[0] = timing.start
            if timing.end > bounds[1]:
                bounds[1] = timing.end
            bounds[2] += 1

def _accumulate_pipe_stats(self, event: Event, timing: EventTiming, unit_latency: dict) -> None:
    """处理 `_accumulate_pipe_stats` 的职责。"""
    if event.resource is None:
        return
    unit = event.resource.unit
    core_type = unit.core_type.desc
    if core_type not in {"AIC", "AIV"}:
        return
    lane = event.resource.lane if core_type == "AIV" else None
    cv_group = event.resource.cv_group
    key = (cv_group, core_type, lane)
    stats = self._pipe_stats.setdefault(
        key,
        {
            "cv_group": cv_group,
            "core_type": core_type,
            "lane": lane,
            "sub_block_id": "cube0" if core_type == "AIC" else f"vector{lane if lane is not None else 0}",
            "active_start": None,
            "active_end": None,
            "event_count": 0,
            "pipe_busy_us": {},
        },
    )
    stats["event_count"] += 1
    if stats["active_start"] is None or timing.start < stats["active_start"]:
        stats["active_start"] = timing.start
    if stats["active_end"] is None or timing.end > stats["active_end"]:
        stats["active_end"] = timing.end
    pipe_busy = stats["pipe_busy_us"]
    if unit_latency:
        for latency_unit, unit_duration in unit_latency.items():
            pipe_busy[latency_unit.desc] = pipe_busy.get(latency_unit.desc, 0.0) + float(unit_duration or 0.0)
    else:
        pipe_busy[unit.desc] = pipe_busy.get(unit.desc, 0.0) + timing.duration

def _trace_row(self, event: Event, timing: EventTiming) -> dict:
    """处理 `_trace_row` 的职责。"""
    unit_latency = event.attrs.get("_unit_latency") or {}
    resource_key = self._resource_key(event.resource)
    costmodel_info = event.attrs.get("_costmodel") or {}
    return {
        "event_id": event.id,
        "source": event.attrs.get("source"),
        "small_packet_transfers": costmodel_info.get("small_packet_transfers", []),
        "task_id": event.task_id,
        "subtask_id": event.subtask_id,
        "op": event.op_code.value,
        "duration_model_key": event.duration_model_key,
        "resource": event.resource.unit.desc if event.resource else None,
        "resource_id": resource_key,
        "cv_group": (
            event.resource.cv_group if event.resource else event.attrs.get("cv_group")
        ),
        "lane": event.resource.lane if event.resource else event.attrs.get("aiv_lane"),
        "physical_core": (
            event.resource.physical_core
            if event.resource
            else event.attrs.get("physical_core")
        ),
        "start": timing.start,
        "end": timing.end,
        "duration": timing.duration,
        "cycles": event.attrs.get("_cycles"),
        "pipeline_stage": event.attrs.get("pipeline_stage"),
        "pipeline_role": event.attrs.get("pipeline_role"),
        "workspace": event.attrs.get("workspace"),
        "workspace_slot": event.attrs.get("workspace_slot"),
        "unit_latency": {unit.desc: value for unit, value in unit_latency.items()},
        "data_transfer": {
            f"{path[0].name}_2_{path[1].name}": data_size
            for path, data_size in (event.attrs.get("_data_transfer") or {}).items()
        },
        "small_pkt_transfer": {
            f"{path[0].name}_2_{path[1].name}": data_size
            for path, data_size in (
                event.attrs.get("_small_pkt_transfer") or {}
            ).items()
        },
        "vector_chain": event.attrs.get("_vector_chain"),
        **(
            {"copy_pipeline": event.attrs["_copy_pipeline"]}
            if "_copy_pipeline" in event.attrs
            else {}
        ),
        **(
            {"shared_hbm": event.attrs["_shared_hbm"]}
            if "_shared_hbm" in event.attrs
            else {}
        ),
        "predecessors": [
            {"event_id": pred.event_id, "kind": pred.kind.value, "reason": pred.reason}
            for pred in event.predecessors
        ],
        "costmodel": self._trace_costmodel(costmodel_info),
    }

def _trace_costmodel(self, costmodel_info: dict[str, Any]) -> dict[str, Any] | None:
    """处理 `_trace_costmodel` 的职责。"""
    if not costmodel_info:
        return None
    if costmodel_info.get("used_suite") == "triton":
        return dict(costmodel_info)
    if not (costmodel_info.get("fallback") or costmodel_info.get("placeholder")
            or "source" in costmodel_info or "model_status" in costmodel_info
            or "external_sort_instructions" in costmodel_info or "timing_scope" in costmodel_info):
        return None
    return {
        key: costmodel_info.get(key)
        for key in (
            "tileop",
            "requested_suite",
            "used_suite",
            "arch",
            "version",
            "status",
            "status_reason",
            "placeholder",
            "fallback",
            "reason",
            "source",
            "lowering_version",
            "model_status",
            "normalizes_output",
            "is_update",
            "is_basic_block",
            "stats_width",
            "split_m",
            "unmodeled_boundary",
            "transfer_instructions",
            "external_sort_instructions",
            "execution_domain",
            "operand_model",
            "timing_scope",
            "unmodeled_work",
            "api_overload",
        )
        if key in costmodel_info
    }

# ----- per-subtask RAW/WAR/WAW tracker helpers (P1: offset-keyed, max-end) -----
