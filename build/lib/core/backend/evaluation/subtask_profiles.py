# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

from core.backend.evaluation.event_builder import SYNC_OPS
from core.backend.evaluation.cache_tracker import CacheMode
from core.common.entity import CoreUnit, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import ForOp, IfOp, MirNode, MirOp
from core.frontend.ir.mir.event_view import Event, EventTiming, PredecessorKind, ResourceId
from core.frontend.ir.mir.op_defs import BUILTIN_OP_DEFS
from core.backend.planning.subtask_graph import SubTask

@dataclass(frozen=True)
class ProfileEvent:
    """处理 `ProfileEvent` 的职责。"""
    op_code: TileOpCode
    resource: ResourceId | None
    rel_start: float
    rel_end: float
    duration: float
    unit_latency: dict[CoreUnit, float]
    data_transfer: dict[tuple[MemLoc, MemLoc], float]
    small_pkt_transfer: dict[tuple[MemLoc, MemLoc], float]
    cycles: float

@dataclass(frozen=True)
class SubTaskProfile:
    """处理 `SubTaskProfile` 的职责。"""
    events: tuple[ProfileEvent, ...]
    duration: float
    event_count: int

@dataclass(frozen=True)
class TopologyPredecessor:
    """处理 `TopologyPredecessor` 的职责。"""
    event_index: int
    kind: PredecessorKind
    reason: str | None

@dataclass(frozen=True)
class SubTaskTopology:
    """处理 `SubTaskTopology` 的职责。"""
    predecessors: tuple[tuple[TopologyPredecessor, ...], ...]

def _subtask_cache_enabled(self) -> bool:
    """处理 `_subtask_cache_enabled` 的职责。"""
    return (
        self.fast_mode
        and self.subtask_profile_cache
        and not self.collect_small_packets
        and not self.retain_trace
        and not self.retain_events
        and not self.collect_debug_timeline
        and self.cache_mode == CacheMode.OFF
    )

def _cache_signature(self, subtask: SubTask) -> tuple:
    """处理 `_cache_signature` 的职责。"""
    scope = (subtask.task_name, subtask.core_type, subtask.lane)
    invariant = self._task_invariance.get(scope)
    if invariant is None:
        invariant = self._task_is_invariant(subtask)
        self._task_invariance[scope] = invariant
    if invariant:
        signature = self._task_signatures.get(scope)
        if signature is None:
            signature = self._subtask_signature(subtask)
            self._task_signatures[scope] = signature
        return ("task", scope, signature)
    return ("subtask", self._subtask_signature(subtask))

def _topology_key(self, subtask: SubTask) -> tuple[str, str, int | None] | None:
    """处理 `_topology_key` 的职责。"""
    if self._subtask_cache_enabled():
        return None
    scope = (subtask.task_name, subtask.core_type, subtask.lane)
    invariant = self._task_invariance.get(scope)
    if invariant is None:
        invariant = self._task_is_invariant(subtask)
        self._task_invariance[scope] = invariant
    return scope if invariant else None

def _task_is_invariant(self, subtask: SubTask) -> bool:
    """处理 `_task_is_invariant` 的职责。"""
    index_names = set(subtask.index_env)
    if not index_names:
        return True

    def mentions_index(value: Any) -> bool:
        """处理 `mentions_index` 的职责。"""
        if isinstance(value, str):
            return any(re.search(rf"\b{re.escape(name)}\b", value) for name in index_names)
        if isinstance(value, dict):
            return any(mentions_index(key) or mentions_index(item) for key, item in value.items())
        if isinstance(value, (list, tuple, set)):
            return any(mentions_index(item) for item in value)
        return False

    def scan(nodes: list[MirNode]) -> bool:
        """处理 `scan` 的职责。"""
        for node in nodes:
            if isinstance(node, MirOp):
                if node.op in SYNC_OPS:
                    return True
                if mentions_index(node.attrs):
                    return True
                for effect in node.effects:
                    region = effect.region
                    # Instance-specific offsets identify different tiles,
                    # but do not change the local event shape or topology.
                    if mentions_index((region.sizes, region.attrs)):
                        return True
            elif isinstance(node, ForOp):
                if mentions_index((node.start, node.end, node.step, node.attrs)) or scan(node.body):
                    return True
            elif isinstance(node, IfOp):
                if mentions_index((node.condition, node.attrs)) or scan(node.then_body) or scan(node.else_body):
                    return True
        return False

    return not scan(subtask.body)

def _subtask_signature(self, subtask: SubTask) -> tuple:
    """处理 `_subtask_signature` 的职责。"""
    entries = []
    for op, loop_env in self._iter_ops(subtask.body, subtask):
        if op.op in {"ts.alloc", "ts.channel_pop"}:
            continue
        if op.op == "ts.channel_push":
            continue
        op_def = BUILTIN_OP_DEFS.get(op.op)
        resource = self._resource_from_op(op, subtask, op_def.core_units if op_def is not None else (), loop_env)
        aiv_lane = resource.lane if resource is not None and resource.unit.core_type.desc == "AIV" else None
        regions = []
        for effect in op.effects:
            region = self._bind_region(effect.region, subtask, loop_env, aiv_lane)
            regions.append((
                effect.kind.value,
                region.mem_loc.value,
                str(region.dtype),
                tuple(region.sizes),
                tuple(region.attrs.get("raw_shape", region.sizes)),
            ))
        entries.append((
            op.op,
            resource.unit.desc if resource else None,
            aiv_lane,
            tuple(regions),
            self._signature_attrs(op.attrs, subtask, loop_env),
        ))
    return subtask.task_name, subtask.core_type, subtask.lane, tuple(entries)

def _signature_attrs(self, attrs: dict[str, Any], subtask: SubTask, loop_env: dict[str, Any] | None) -> tuple:
    """处理 `_signature_attrs` 的职责。"""
    values = []
    for key, value in sorted(attrs.items()):
        if key.startswith("_"):
            continue
        values.append((key, self._signature_value(value, subtask, loop_env)))
    return tuple(values)

def _freeze_resolved_signature(value: Any) -> Any:
    """Freeze evaluated runtime containers without evaluating their strings again."""
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_resolved_signature(item) for item in value)
    if isinstance(value, dict):
        return tuple((str(key), _freeze_resolved_signature(item))
                     for key, item in sorted(value.items()))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value

def _signature_value(self, value: Any, subtask: SubTask, loop_env: dict[str, Any] | None) -> Any:
    """处理 `_signature_value` 的职责。"""
    if isinstance(value, (list, tuple)):
        return tuple(self._signature_value(item, subtask, loop_env) for item in value)
    if isinstance(value, dict):
        return tuple((str(key), self._signature_value(item, subtask, loop_env)) for key, item in sorted(value.items()))
    if isinstance(value, str):
        return _freeze_resolved_signature(self._eval_region_dim(value, subtask, loop_env))
    try:
        hash(value)
    except TypeError:
        return repr(value)
    return value

def _build_subtask_profile(self, events: list[tuple[Event, EventTiming]] | None) -> SubTaskProfile | None:
    """构建subtask profile相关内容。"""
    if not events:
        return None
    base_start = min(timing.start for _event, timing in events)
    profile_events = []
    for event, timing in events:
        profile_events.append(ProfileEvent(
            op_code=event.op_code,
            resource=event.resource,
            rel_start=timing.start - base_start,
            rel_end=timing.end - base_start,
            duration=timing.duration,
            unit_latency=dict(event.attrs.get("_unit_latency") or {}),
            data_transfer=dict(event.attrs.get("_data_transfer") or {}),
            small_pkt_transfer=dict(event.attrs.get("_small_pkt_transfer") or {}),
            cycles=float(event.attrs.get("_cycles") or 0.0),
        ))
    return SubTaskProfile(
        events=tuple(profile_events),
        duration=max(item.rel_end for item in profile_events),
        event_count=len(profile_events),
    )

def _replay_subtask_profile(self, subtask: SubTask, profile: SubTaskProfile) -> None:
    """处理 `_replay_subtask_profile` 的职责。"""
    external_ready = 0.0
    for dep_subtask_id in self._subtask_dependencies.get(subtask.id, set()):
        dep_event_id = self._last_event_by_subtask.get(dep_subtask_id)
        if dep_event_id is not None:
            external_ready = max(external_ready, self._timings[dep_event_id].end)
    shift = external_ready
    for item in profile.events:
        resource = item.resource
        if resource is not None:
            resource = ResourceId(
                unit=resource.unit,
                cv_group=subtask.cv_group,
                lane=resource.lane,
                physical_core=subtask.physical_core,
            )
            shift = max(shift, self._resource_ready.get(resource, 0.0) - item.rel_start)
    last_event_id = None
    last_event_end = shift
    for item in profile.events:
        event_id = self._next_event_id
        self._next_event_id += 1
        start = shift + item.rel_start
        end = shift + item.rel_end
        timing = EventTiming(event_id, start, end, item.duration)
        self._timings[event_id] = timing
        resource = item.resource
        if resource is not None:
            resource = ResourceId(
                unit=resource.unit,
                cv_group=subtask.cv_group,
                lane=resource.lane,
                physical_core=subtask.physical_core,
            )
        event = Event(
            id=event_id,
            op_code=item.op_code,
            resource=resource,
            task_id=subtask.task_name,
            subtask_id=subtask.id,
            duration_model_key=item.op_code.name,
            attrs={
                "cv_group": subtask.cv_group,
                "aiv_lane": resource.lane if resource is not None else subtask.lane,
                "physical_core": subtask.physical_core,
                "_unit_latency": item.unit_latency,
                "_data_transfer": item.data_transfer,
                "_small_pkt_transfer": item.small_pkt_transfer,
                "_cycles": item.cycles,
            },
        )
        self._accumulate_result(event, timing)
        if resource is not None:
            self._resource_ready[resource] = max(self._resource_ready.get(resource, 0.0), end)
            self._last_by_resource[resource] = event_id
        if end >= last_event_end:
            last_event_id = event_id
            last_event_end = end
    if last_event_id is not None:
        self._last_event_by_subtask[subtask.id] = last_event_id
        self._subtask_max_end_event[subtask.id] = last_event_id
    self._fast_mode_metadata["subtask_profile_replay_count"] = (
        self._fast_mode_metadata.get("subtask_profile_replay_count", 0) + 1
    )
