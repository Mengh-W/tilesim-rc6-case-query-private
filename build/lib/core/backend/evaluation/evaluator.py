# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 evaluator 相关实现。"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import re
import time
from typing import Any

from core.backend.evaluation.access_index import AccessIndex
from core.backend.evaluation.memory_geometry import spans_overlap, spans_cover
from core.backend.evaluation.dependence import SubTaskAccessSummary, verify_subtask_dag
from core.backend.planning.execution_plan import ExecutionPlan, OrderingPlan, PlacementPlan
from core.backend.planning.symbols import SymbolEnv
from core.common.entity import CoreUnit, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.backend.evaluation.cache_tracker import (
    CacheCapacityDeadlock,
    CacheMode,
    CacheTracker,
)
from core.backend.evaluation.duration_provider import DefaultDurationProvider, DurationProvider
from core.backend.evaluation.channel_runtime import ChannelRuntime as _ChannelRuntime
from core.backend.evaluation.cache_effects import (
    cache_effect_from_event,
    cache_effect_from_mmad,
    cache_effect_from_vec,
)
from core.backend.evaluation.result_builder import build_operator_result
from core.backend.evaluation import event_builder
from core.backend.evaluation import subtask_profiles
from core.backend.evaluation import event_recording
from core.backend.evaluation.subtask_profiles import (
    ProfileEvent as _ProfileEvent,
    SubTaskProfile as _SubTaskProfile,
    SubTaskTopology as _SubTaskTopology,
    TopologyPredecessor as _TopologyPredecessor,
)
from core.frontend.ir.mir.core import ForOp, FuncOp, IfOp, MirNode, MirOp
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, EventTiming, PredecessorKind, ResourceId
from core.frontend.ir.mir.op_defs import BUILTIN_OP_DEFS
from core.backend.planning.subtask_graph import SubTask, SubTaskGraph
from core.pipeline.basic_operator import OperatorResult


@dataclass
class _RegionAccess:
    """处理 `_RegionAccess` 的职责。"""
    event_id: int
    region: TensorRegion


@dataclass
class _SlotEvents:
    """Actual accesses to a fixed pipe slot; joined writers may run concurrently."""
    token: object
    previous: set[int] = field(default_factory=set)
    reads: set[int] = field(default_factory=set)
    writes: dict[int, set[int]] = field(default_factory=dict)

    def accesses(self) -> set[int]:
        return self.reads.union(*self.writes.values())


_SYNC_OPS = frozenset({
    "ts.barrier", "ts.barrier_all", "ts.set_flag", "ts.wait_flag", "ts.sync_all",
    "ts.set_load_data_repeat", "ts.set_fmatrix", "ts.set_hf32", "ts.set_hf32_mode",
    "ts.data_cache_clean_and_invalid", "ts.set_l2_cache_hint",
    "ts.set_atomic_add", "ts.set_atomic_max", "ts.set_atomic_min", "ts.set_atomic_none",
    "ts.matmul_set_tensor_a", "ts.matmul_set_tensor_b", "ts.matmul_set_bias",
    "ts.matmul_set_org_shape", "ts.matmul_set_single_shape",
    "ts.matmul_wait_iterate_all", "ts.matmul_end",
})
_NON_REGION_OPS = frozenset({"ts.alloc", "ts.channel_push", "ts.channel_pop", *_SYNC_OPS})
_STATE_SYNC_OPCODES = frozenset({
    TileOpCode.SET_LOAD_DATA_REPEAT, TileOpCode.SET_FMATRIX,
    TileOpCode.SET_HF32, TileOpCode.SET_HF32_MODE,
    TileOpCode.DATA_CACHE_CLEAN_AND_INVALID, TileOpCode.SET_L2_CACHE_HINT,
    TileOpCode.SET_ATOMIC_ADD, TileOpCode.SET_ATOMIC_MAX,
    TileOpCode.SET_ATOMIC_MIN, TileOpCode.SET_ATOMIC_NONE,
    TileOpCode.MATMUL_SET_TENSOR_A, TileOpCode.MATMUL_SET_TENSOR_B,
    TileOpCode.MATMUL_SET_BIAS, TileOpCode.MATMUL_SET_ORG_SHAPE,
    TileOpCode.MATMUL_SET_SINGLE_SHAPE, TileOpCode.MATMUL_WAIT_ITERATE_ALL,
    TileOpCode.MATMUL_END,
})


@dataclass
class EventEvalResult:
    """处理 `EventEvalResult` 的职责。"""
    operator_result: OperatorResult
    subtask_order: list[str]
    events: list[Event]
    timings: dict[int, EventTiming]


@dataclass
class EventEvaluator:
    """处理 `EventEvaluator` 的职责。"""
    cv_group_num: int = 1
    aiv_lanes_per_group: int = 2
    default_duration: float = 1.0
    duration_provider: DurationProvider | None = None
    execution_plan: ExecutionPlan | None = None
    symbols: SymbolEnv = field(default_factory=SymbolEnv)
    cache_mode: CacheMode = CacheMode.OFF
    cache_capacities: dict[MemLoc, int] = field(default_factory=dict)
    # F4: per-event Event objects and trace rows are NOT retained by default — all result
    # statistics are accumulated incrementally (see event_recording/result_builder). This
    # collapses the gen2 working set that made large-N runs O(N)-memory + GC-superlinear.
    retain_events: bool = False   # set True to populate EventEvalResult.events (tests)
    retain_trace: bool = True     # set False to skip result.trace (e.g. latency-only runs)
    collect_pipe_utilization: bool = True
    collect_debug_timeline: bool = True
    fast_mode: bool = False
    critical_core_only: bool = False
    subtask_profile_cache: bool = True
    collect_small_packets: bool = False
    _cache_tracker: CacheTracker | None = None
    _next_event_id: int = 0
    _resource_ready: dict[ResourceId, float] = field(default_factory=dict)
    _last_by_resource: dict[ResourceId, int] = field(default_factory=dict)
    # Per-subtask RAW/WAR/WAW trackers (reset on each _eval_subtask entry; see P0/P1).
    # Outer key = TensorRegion.storage_key (buffer identity); inner key = exact offset
    # tuple (a tile). Keeping the max-end access per (buffer, offset) makes register and
    # same-tile WAW O(1), and disjoint-tile writes never scan each other. Cross-task deps
    # are carried by pipe SYNC, so this is scoped strictly within one subtask.
    _dep_writers: dict[str, dict[tuple | None, _RegionAccess]] = field(default_factory=dict)
    _dep_readers: dict[str, dict[tuple | None, _RegionAccess]] = field(default_factory=dict)
    _timings: dict[int, EventTiming] = field(default_factory=dict)
    _events: list[Event] = field(default_factory=list)
    _last_event_by_subtask: dict[str, int] = field(default_factory=dict)
    _event_ids_by_subtask: dict[str, list[int]] = field(default_factory=dict)
    # Barrier fanout fix: a barrier only needs to wait for the latest-finishing prior event
    # in its subtask (max-end), not every prior event. Tracking that one id is O(1) per
    # barrier instead of O(events-in-subtask) — eliminates an O(N) predecessors-per-barrier
    # O(N²)-total cost that dominated large-N barrier-heavy runs (latency unchanged).
    _subtask_max_end_event: dict[str, int] = field(default_factory=dict)
    _last_sync_by_subtask: dict[str, int] = field(default_factory=dict)
    _flag_events: dict[str, int] = field(default_factory=dict)
    _hivm_pipe_fences: dict[tuple, int] = field(default_factory=dict)
    _hivm_local_flags: dict[tuple, int] = field(default_factory=dict)
    _subtask_dependencies: dict[str, set[str]] = field(default_factory=dict)
    _graph: SubTaskGraph | None = None
    # Task-level pipe sync: logical ready marker per (channel, token, producer subtask).
    # Recorded at each ts.channel_push as the producer subtask's max-end event AT THE
    # PUSH POINT (or None when the push precedes any real event). Consumers add SYNC
    # predecessors against this marker instead of the producer's last event, so events
    # after push() (e.g. softmaxMax writeback) no longer block the consumer.
    _channel_ready_markers: dict[tuple[str, Any, str], int | None] = field(default_factory=dict)
    _edges_by_dst: dict[str, dict[str, list]] = field(default_factory=dict)
    _active_aic_core_count: int = 1
    _active_aiv_core_count: int = 1
    _vector_chain_tail: dict[ResourceId, int] = field(default_factory=dict)
    _resource_key_cache: dict[ResourceId, str] = field(default_factory=dict)
    _subtask_profiles: dict[tuple, _SubTaskProfile] = field(default_factory=dict)
    _task_signatures: dict[tuple[str, str, int | None], tuple] = field(default_factory=dict)
    _task_invariance: dict[tuple[str, str, int | None], bool] = field(default_factory=dict)
    _subtask_topologies: dict[tuple[str, str, int | None], _SubTaskTopology] = field(default_factory=dict)
    _current_profile_events: list[tuple[Event, EventTiming]] | None = None
    _fast_mode_metadata: dict[str, Any] = field(default_factory=dict)

    # MIR traversal, region binding and Event construction live together in
    # event_builder.py. Binding them here keeps one evaluator state object and
    # avoids a forwarding wrapper layer.
    _iter_ops = event_builder._iter_ops
    _eval_condition = event_builder._eval_condition
    _op_needs_symbol_env = event_builder._op_needs_symbol_env
    _event_from_op = event_builder._event_from_op
    _workspace_attrs_from_regions = event_builder._workspace_attrs_from_regions
    _event_from_sync_op = event_builder._event_from_sync_op
    _event_from_channel_push = event_builder._event_from_channel_push
    _bind_region = event_builder._bind_region
    _eval_region_dim = event_builder._eval_region_dim
    _event_eval_env = event_builder._event_eval_env
    _workspace_alias = event_builder._workspace_alias
    _eval_namespace = event_builder._eval_namespace
    _resource_from_op = event_builder._resource_from_op
    _aiv_lane_from_attrs = event_builder._aiv_lane_from_attrs
    _region_from_value = event_builder._region_from_value

    # Fast-mode profile reuse is isolated from normal event scheduling.
    _subtask_cache_enabled = subtask_profiles._subtask_cache_enabled
    _cache_signature = subtask_profiles._cache_signature
    _topology_key = subtask_profiles._topology_key
    _task_is_invariant = subtask_profiles._task_is_invariant
    _subtask_signature = subtask_profiles._subtask_signature
    _signature_attrs = subtask_profiles._signature_attrs
    _signature_value = subtask_profiles._signature_value
    _build_subtask_profile = subtask_profiles._build_subtask_profile
    _replay_subtask_profile = subtask_profiles._replay_subtask_profile

    # Incremental accounting is independent from scheduling decisions.
    _record_event = event_recording._record_event
    _accumulate_result = event_recording._accumulate_result
    _accumulate_pipe_stats = event_recording._accumulate_pipe_stats
    _trace_row = event_recording._trace_row
    _trace_costmodel = event_recording._trace_costmodel

    def run_func(self, func: FuncOp) -> EventEvalResult:
        """执行func相关内容。"""
        self._reset_runtime_state()
        if self.execution_plan is None:
            raise ValueError("EventEvaluator requires a concrete ExecutionPlan")
        placement_bindings = self.execution_plan.placement.bindings
        profile: dict[str, float] = {}
        phase_start = time.perf_counter()
        graph = SubTaskGraph.from_func(
            func,
            self.cv_group_num,
            self.aiv_lanes_per_group,
            placement_bindings=placement_bindings,
            symbols=self.symbols,
        )
        profile["subtask_graph_s"] = time.perf_counter() - phase_start
        phase_start = time.perf_counter()
        graph.dependencies = self._build_subtask_dependencies(graph)
        self._set_active_core_counts(graph)
        execution_plan = self.execution_plan
        # A global fixed slot can have writers and readers on different CV groups.
        shared_slots = any(c.attrs.get("fixed_slots") and c.bind == "global" for c in graph.channels.values())
        if (self.fast_mode and self.critical_core_only and not shared_slots
                and not any(t.task_attrs.get('hivm_shared_state') for t in graph.subtasks)):
            selected_cv_group = self._select_critical_cv_group(graph)
            graph = self._filter_graph_by_cv_group(graph, selected_cv_group)
            execution_plan = self._filter_execution_plan(execution_plan, graph)
            self._fast_mode_metadata.update({
                "enabled": True,
                "critical_core_only": True,
                "selected_cv_group": selected_cv_group,
                "subtask_profile_cache": self._subtask_cache_enabled(),
                "retained_subtasks": len(graph.subtasks),
            })
        else:
            self._fast_mode_metadata.update({"enabled": False})
        self._subtask_dependencies = graph.dependencies
        self._graph = graph
        edges_by_dst: dict[str, dict[str, list]] = {}
        for edge in graph.edges:
            edges_by_dst.setdefault(edge.dst, {}).setdefault(edge.src, []).append(edge)
        self._edges_by_dst = edges_by_dst
        profile["dependency_build_s"] = time.perf_counter() - phase_start
        result = self._run_execution_plan(graph, execution_plan)
        result.operator_result._runtime_profile.update(profile)
        return result

    def _set_active_core_counts(self, graph: SubTaskGraph) -> None:
        """Resolve physical launch occupancy used by aggregate bandwidth models.

        A HiVM entry is a single-core program.  Consequently a graph made from
        HiVM often contains only one representative subtask even when hardware
        launches 28 AICs or 56 AIVs.  Prefer explicit profiler launch metadata,
        otherwise recover occupancy from ``logical_block_num`` annotations.
        """
        aic_resources = set()
        aiv_resources = set()
        for subtask in graph.subtasks:
            group = subtask.physical_core if subtask.physical_core is not None else subtask.cv_group
            if subtask.core_type in {"AIC", "MIX"}:
                aic_resources.add(group)
            if subtask.core_type == "AIV":
                aiv_resources.add((group, subtask.lane or 0))
            elif subtask.core_type == "MIX":
                for lane in range(max(1, self.aiv_lanes_per_group)):
                    aiv_resources.add((group, lane))
        active_aic = max(1, len(aic_resources))
        active_aiv = max(1, len(aiv_resources))
        explicit_aic = []
        explicit_aiv = []
        inferred_aic = []
        inferred_aiv = []
        for subtask in graph.subtasks:
            attrs = subtask.task_attrs or {}
            if attrs.get("launch_aic_core_count") is not None:
                explicit_aic.append(int(attrs["launch_aic_core_count"]))
            if attrs.get("launch_aiv_core_count") is not None:
                explicit_aiv.append(int(attrs["launch_aiv_core_count"]))
            logical_blocks = attrs.get("logical_block_num")
            if logical_blocks is None:
                continue
            logical_blocks = max(1, int(logical_blocks))
            if subtask.core_type in {"AIC", "MIX"}:
                inferred_aic.append(logical_blocks)
            if subtask.core_type == "AIV":
                lanes = self.aiv_lanes_per_group if attrs.get("uses_sub_block_idx") else 1
                inferred_aiv.append(logical_blocks * max(1, lanes))
            elif subtask.core_type == "MIX":
                inferred_aiv.append(logical_blocks * max(1, self.aiv_lanes_per_group))

        if explicit_aic:
            positive = [value for value in explicit_aic if value > 0]
            active_aic = max(positive) if positive else active_aic
        elif inferred_aic:
            active_aic = max(active_aic, max(inferred_aic))
        if explicit_aiv:
            positive = [value for value in explicit_aiv if value > 0]
            active_aiv = max(positive) if positive else active_aiv
        elif inferred_aiv:
            active_aiv = max(active_aiv, max(inferred_aiv))

        # Do not let malformed or stale metadata exceed the configured device.
        max_aic = max(1, self.cv_group_num)
        max_aiv = max(1, self.cv_group_num * self.aiv_lanes_per_group)
        self._active_aic_core_count = min(active_aic, max_aic)
        self._active_aiv_core_count = min(active_aiv, max_aiv)

    def _select_critical_cv_group(self, graph: SubTaskGraph) -> int | None:
        """处理 `_select_critical_cv_group` 的职责。"""
        scores: dict[int | None, int] = {}
        for subtask in graph.subtasks:
            group = subtask.cv_group
            scores[group] = scores.get(group, 0) + self._estimate_subtask_event_count(subtask)
        if not scores:
            return None
        return max(scores, key=lambda group: (scores[group], -(group if isinstance(group, int) else -1)))

    def _estimate_subtask_event_count(self, subtask: SubTask) -> int:
        """估算subtask event count相关内容。"""
        count = 0
        for op, _loop_env in self._iter_ops(subtask.body, subtask):
            if op.op in {"ts.alloc", "ts.channel_pop"}:
                continue
            if op.op == "ts.channel_push":
                continue
            count += 1
        return count

    def _filter_graph_by_cv_group(self, graph: SubTaskGraph, cv_group: int | None) -> SubTaskGraph:
        """处理 `_filter_graph_by_cv_group` 的职责。"""
        subtasks = [subtask for subtask in graph.subtasks if subtask.cv_group == cv_group]
        ids = {subtask.id for subtask in subtasks}
        dependencies = {
            subtask_id: {dep for dep in graph.dependencies.get(subtask_id, set()) if dep in ids}
            for subtask_id in ids
        }
        edges = [edge for edge in graph.edges if edge.src in ids and edge.dst in ids]
        return SubTaskGraph(subtasks=subtasks, channels=graph.channels, dependencies=dependencies,
                            edges=edges, publication_counts=graph.publication_counts)

    def _filter_execution_plan(self, execution_plan: ExecutionPlan, graph: SubTaskGraph) -> ExecutionPlan:
        """处理 `_filter_execution_plan` 的职责。"""
        ids = {subtask.id for subtask in graph.subtasks}
        return ExecutionPlan(
            placement=PlacementPlan(bindings={
                subtask_id: binding
                for subtask_id, binding in execution_plan.placement.bindings.items()
                if subtask_id in ids
            }),
            ordering=OrderingPlan(subtask_order=tuple(
                subtask_id for subtask_id in execution_plan.ordering.subtask_order if subtask_id in ids
            )),
            metadata={**execution_plan.metadata, "fast_mode": "critical_core"},
        )

    def _run_execution_plan(self, graph: SubTaskGraph, execution_plan: ExecutionPlan) -> EventEvalResult:
        """执行execution plan相关内容。"""
        phase_start = time.perf_counter()
        channel_runtime = _ChannelRuntime(graph, record_actions=self.collect_debug_timeline)
        done: set[str] = set()
        order: list[str] = []
        subtask_by_id = {subtask.id: subtask for subtask in graph.subtasks}
        if any(t.task_attrs.get('hivm_shared_state') for t in graph.subtasks):
            from core.backend.evaluation.hivm_shared_state import run
            order = run(self, graph, execution_plan)
            self._finish_event_preparation()
            operator_result = build_operator_result(self, order, channel_runtime.actions, execution_plan)
            operator_result._runtime_profile['execution_loop_s'] = time.perf_counter() - phase_start
            return EventEvalResult(operator_result, order, self._events, self._timings)
        for subtask_id in execution_plan.ordering.subtask_order:
            if subtask_id not in subtask_by_id:
                raise RuntimeError(
                    f"InvalidExecutionPlan: unknown subtask {subtask_id!r}; "
                    f"available={sorted(subtask_by_id)}"
                )
            subtask = subtask_by_id[subtask_id]
            missing = graph.dependencies.get(subtask_id, set()) - done
            if missing:
                raise RuntimeError(f"InvalidExecutionPlan: subtask {subtask_id!r} depends on unfinished {sorted(missing)}")
            block_reasons = channel_runtime.block_reasons(subtask)
            if block_reasons:
                raise RuntimeError(
                    f"InvalidExecutionPlan: subtask {subtask_id!r} violates channel runtime constraints: "
                    f"{block_reasons}"
                )
            self._eval_subtask(subtask)
            channel_runtime.commit(subtask)
            done.add(subtask.id)
            order.append(subtask.id)
        eval_loop_s = time.perf_counter() - phase_start
        self._finish_event_preparation()
        phase_start = time.perf_counter()
        operator_result = build_operator_result(self, order, channel_runtime.actions, execution_plan)
        operator_result._runtime_profile["execution_loop_s"] = eval_loop_s
        operator_result._runtime_profile["operator_result_build_s"] = time.perf_counter() - phase_start
        return EventEvalResult(operator_result, order, self._events, self._timings)

    def _finish_event_preparation(self) -> None:
        """Optional whole-graph scheduling step; ordinary evaluation is streaming."""

    def _before_event_duration(self, event: Event, start: float) -> None:
        """Hook for stateful models when an event is committed for execution."""

    def _build_subtask_dependencies(self, graph: SubTaskGraph) -> dict[str, set[str]]:
        # Cross-task dependencies are explicit: they come only from pipe push/pop
        # edges in SubTaskGraph.from_func. Per-subtask RAW/WAR/WAW within one task is
        # handled separately by the event-level tracker. Bare cross-task GM sharing
        # is a modeling error, not an implicit scheduling edge.
        """构建subtask dependencies相关内容。"""
        dependencies = {subtask.id: set(graph.dependencies.get(subtask.id, set())) for subtask in graph.subtasks}
        self._verify_no_bare_cross_task_memory(graph, dependencies)
        verify_subtask_dag(dependencies)
        return dependencies

    def _summarize_subtask_accesses(self, subtask: SubTask) -> SubTaskAccessSummary:
        """处理 `_summarize_subtask_accesses` 的职责。"""
        summary = SubTaskAccessSummary(subtask.id)
        def structural_ops(nodes):
            for node in nodes:
                if isinstance(node, MirOp):
                    yield node, {}
                elif isinstance(node, ForOp):
                    yield from structural_ops(node.body)
                elif isinstance(node, IfOp):
                    yield from structural_ops(node.then_body)
                    yield from structural_ops(node.else_body)
        # A preflight memory audit must not execute volatile reads without peers.
        # Conservatively retain both branches; real accesses execute cooperatively.
        operations = (structural_ops(subtask.body) if subtask.task_attrs.get('hivm_shared_state')
                      else self._iter_ops(subtask.body, subtask))
        for op, loop_env in operations:
            if op.op in _NON_REGION_OPS:
                continue
            aiv_lane = self._aiv_lane_from_attrs(op, subtask, loop_env)
            for effect in op.effects:
                # This preflight only checks cross-task GM sharing. Local
                # double-buffer selections require scalar execution, which is
                # deliberately deferred until peers run cooperatively.
                if effect.region.mem_loc != MemLoc.GM:
                    continue
                def alternatives(region):
                    selection = region.attrs.get('gm_selection')
                    if subtask.task_attrs.get('hivm_shared_state') and selection is not None:
                        from dataclasses import replace
                        common = {k: v for k, v in region.attrs.items() if k != 'gm_selection'}
                        for branch in selection[1:]:
                            yield from alternatives(replace(region, attrs={**common, **branch}))
                    else:
                        yield region
                for candidate in alternatives(effect.region):
                    region = self._bind_region(candidate, subtask, loop_env, aiv_lane)
                    if effect.reads:
                        summary.reads.append(region)
                    if effect.writes:
                        summary.writes.append(region)
        return summary

    def _verify_no_bare_cross_task_memory(self, graph: SubTaskGraph, dependencies: dict[str, set[str]]) -> None:
        """验证no bare cross task memory相关内容。"""
        cooperative_groups = {}
        if any(t.task_attrs.get('hivm_shared_state') for t in graph.subtasks):
            from core.backend.evaluation.hivm_shared_state import validate_topology
            cooperative_groups = validate_topology(graph, self.aiv_lanes_per_group)
        summaries = {subtask.id: self._summarize_subtask_accesses(subtask) for subtask in graph.subtasks}
        # Only retain runtime audit history for allocations actually shared
        # across tasks. SSBuffer-only launches do not pay for a second event DAG.
        storage_tasks = defaultdict(set)
        written_storage = set()
        for task_id, summary in summaries.items():
            for region in summary.reads + summary.writes:
                if region.mem_loc == MemLoc.GM:
                    storage_tasks[region.storage_key].add(task_id)
            written_storage.update(r.storage_key for r in summary.writes if r.mem_loc == MemLoc.GM)
        self._hivm_cross_gm_storages = {key for key in written_storage if len(storage_tasks[key]) > 1}
        ancestors = self._dependency_ancestors(dependencies)
        by_storage: dict[str, list[tuple[str, str, TensorRegion]]] = defaultdict(list)
        by_tile: dict[tuple[str, tuple], list[tuple[str, str, TensorRegion]]] = defaultdict(list)
        symbolic_by_storage: dict[str, list[tuple[str, str, TensorRegion]]] = defaultdict(list)

        for subtask in graph.subtasks:
            summary = summaries[subtask.id]
            for access_kind, regions in (("read", summary.reads), ("write", summary.writes)):
                for region in regions:
                    if region.mem_loc != MemLoc.GM:
                        continue
                    if region.attrs.get("workspace_handle"):
                        continue
                    storage_key = region.storage_key
                    offset_key = self._offset_key(region)
                    candidates = list(symbolic_by_storage.get(storage_key, ()))
                    if offset_key is None:
                        candidates.extend(by_storage.get(storage_key, ()))
                    else:
                        candidates.extend(by_tile.get((storage_key, offset_key), ()))
                    for other_subtask, other_kind, other_region in candidates:
                        if other_subtask == subtask.id or (other_kind == "read" and access_kind == "read"):
                            continue
                        if (subtask.id in cooperative_groups and
                            cooperative_groups.get(other_subtask) == cooperative_groups[subtask.id]):
                            # Runtime audit checks actual bound accesses against
                            # completion dependencies established by directed flags.
                            continue
                        if self._explicitly_ordered_by_pipe(other_subtask, subtask.id, ancestors):
                            continue
                        if self._may_overlap_same_storage(other_region, region):
                            reason = self._cross_task_memory_hazard_reason(other_kind, other_region, access_kind, region)
                            raise RuntimeError(
                                "CrossTaskMemoryDependencyError: cross-task GM sharing requires an explicit pipe. "
                                f"subtasks={other_subtask!r},{subtask.id!r}; {reason}"
                            )
                    record = (subtask.id, access_kind, region)
                    by_storage[storage_key].append(record)
                    if offset_key is None:
                        symbolic_by_storage[storage_key].append(record)
                    else:
                        by_tile[(storage_key, offset_key)].append(record)

    @staticmethod
    def _dependency_ancestors(dependencies: dict[str, set[str]]) -> dict[str, set[str]]:
        """处理 `_dependency_ancestors` 的职责。"""
        memo: dict[str, set[str]] = {}

        def visit(node: str) -> set[str]:
            """访问当前对象相关内容。"""
            if node in memo:
                return memo[node]
            out: set[str] = set()
            for pred in dependencies.get(node, set()):
                out.add(pred)
                out.update(visit(pred))
            memo[node] = out
            return out

        return {node: visit(node) for node in dependencies}

    @staticmethod
    def _explicitly_ordered_by_pipe(x: str, y: str, ancestors: dict[str, set[str]]) -> bool:
        """处理 `_explicitly_ordered_by_pipe` 的职责。"""
        return x in ancestors.get(y, set()) or y in ancestors.get(x, set())

    @staticmethod
    def _cross_task_memory_hazard_reason(
        left_kind: str, left: TensorRegion, right_kind: str, right: TensorRegion
    ) -> str:
        """处理 `_cross_task_memory_hazard_reason` 的职责。"""
        if left_kind == "write" and right_kind == "read":
            kind = "RAW"
        elif left_kind == "read" and right_kind == "write":
            kind = "WAR"
        else:
            kind = "WAW"
        return (
            f"{kind} hazard on {left.storage_key!r}; "
            f"left offsets={left.offsets}, sizes={left.sizes}; "
            f"right offsets={right.offsets}, sizes={right.sizes}"
        )

    def _reset_runtime_state(self):
        """处理 `_reset_runtime_state` 的职责。"""
        self._next_event_id = 0
        self._resource_ready = {}
        self._last_by_resource = {}
        self._dep_writers = {}
        self._dep_readers = {}
        self._timings = {}
        self._events = []
        self._last_event_by_subtask = {}
        self._event_ids_by_subtask = {}
        self._subtask_max_end_event = {}
        self._last_sync_by_subtask = {}
        self._flag_events = {}
        self._hivm_pipe_fences = {}
        self._hivm_local_flags = {}
        self._subtask_dependencies = {}
        self._channel_ready_markers = {}
        self._slot_events: dict[tuple[str, int | None, int], _SlotEvents] = {}
        self._edges_by_dst = {}
        self._vector_chain_tail = {}
        self._resource_key_cache = {}
        self._subtask_profiles = {}
        self._task_signatures = {}
        self._task_invariance = {}
        self._subtask_topologies = {}
        self._current_profile_events = None
        self._fast_mode_metadata = {}
        # F4 incremental aggregators (replace the end-of-run pass over _events).
        self._max_end = 0.0
        self._event_count = 0
        self._op_counts: dict[str, int] = {}
        self._op_durations: dict[str, float] = {}
        self._component_time_agg: dict[CoreUnit, float] = {}
        self._resource_busy: dict[str, float] = {}
        self._resource_event_counts: dict[str, int] = {}
        self._pipe_stats: dict[tuple[int | None, str, int | None], dict[str, Any]] = {}
        self._data_transfer_agg: dict[str, float] = {}
        self._small_pkt_agg: dict[str, float] = {}
        self._small_packet_state = None
        self._op_data_transfer: dict[str, dict[str, float]] = {}
        self._aic_cycles = 0
        self._aiv_cycles = 0
        self._predecessor_counts: dict[str, int] = {}
        self._costmodel_fallbacks: list[dict] = []
        self._costmodel_placeholders: list[dict] = []
        self._costmodel_status_records: list[dict] = []
        self._subtask_bounds: dict[str, list] = {}  # subtask_id -> [min_start, max_end, count]
        self._trace_records: list[dict] = []
        # F1: resolve static symbols once + precompile dim expressions (was per-call O(symbols) eval).
        self._static_ns: dict[str, Any] = self.symbols._namespace()
        self._dim_code: dict[str, Any] = {}
        if self.cache_mode != CacheMode.OFF:
            self._cache_tracker = CacheTracker(self.cache_capacities, mode=self.cache_mode)
        else:
            self._cache_tracker = None

    def _eval_subtask(self, subtask: SubTask):
        """处理 `_eval_subtask` 的职责。"""
        # Replaying a timing profile skips the real workspace reads and writes.
        if self._subtask_cache_enabled() and not any(
            a.workspace_slot is not None for a in (*subtask.pops, *subtask.pushes)
        ):
            signature = self._cache_signature(subtask)
            profile = self._subtask_profiles.get(signature)
            if profile is not None:
                self._replay_subtask_profile(subtask, profile)
                return
            self._current_profile_events = []
            self._eval_subtask_exact(subtask)
            profile = self._build_subtask_profile(self._current_profile_events)
            self._current_profile_events = None
            if profile is not None:
                self._subtask_profiles[signature] = profile
                self._fast_mode_metadata["subtask_profile_cache_size"] = len(self._subtask_profiles)
            return
        self._eval_subtask_exact(subtask)

    def _eval_subtask_exact(self, subtask: SubTask):
        # P0: RAW/WAR/WAW tracking is scoped strictly within this subtask. Cross-task
        # ordering is carried by pipe push/pop -> SYNC predecessors
        # (_add_subtask_dependency_predecessors), so intra-subtask region hazards do not
        # need to see other subtasks' accesses.
        """处理 `_eval_subtask_exact` 的职责。"""
        self._dep_writers = {}
        self._dep_readers = {}
        consumed = {a.channel: a for a in subtask.pops if a.workspace_slot is not None}
        produced = {a.channel: a for a in subtask.pushes if a.workspace_slot is not None}
        read_tokens = {(a.channel, a.token, a.stage) for a in subtask.pops if a.workspace_slot is not None}
        previous_stage_accesses = {}
        for channel, access in produced.items():
            if access.stage:
                group = subtask.cv_group if self._graph.channels[channel].bind == "same_cv_group" else None
                slot = self._slot_events.get((channel, group, access.workspace_slot))
                if slot and slot.token == access.token:
                    # Writes wait for prior tasks' accesses. Alternating reads/writes
                    # inside this task are ordered by its usual slice dependencies.
                    previous_stage_accesses[channel] = slot.accesses() | slot.previous
        fixed_reads = produced | consumed
        fixed_writes = consumed | produced
        first_event = True
        # Inherited input slots can change which local regions overlap.
        topology_key = None if fixed_reads else self._topology_key(subtask)
        topology = self._subtask_topologies.get(topology_key) if topology_key is not None else None
        local_events: list[Event] = []
        scalar_tail = None
        strict_hivm = subtask.task_attrs.get("hivm_strict_semantics", False)
        for op, loop_env in self._iter_ops(subtask.body, subtask):
            event = self._event_from_op(op, subtask, loop_env, fixed_reads=fixed_reads, fixed_writes=fixed_writes)
            if event is None:
                if op.op == "ts.channel_push":
                    # 0-cost push: marker = max-end event before the push (None if the
                    # push precedes any real event; consumer then needs no event dep).
                    self._record_channel_ready_marker(op, subtask, loop_env)
                continue
            event_index = len(local_events)
            if topology is None:
                self._add_predecessors(event)
            else:
                self._add_dynamic_event_predecessors(event)
                if event_index >= len(topology.predecessors):
                    # The static guard should make this unreachable. Keep the
                    # fallback local so a future unsupported dynamic op does
                    # not silently lose dependencies.
                    self._add_predecessors(event)
                else:
                    for predecessor in topology.predecessors[event_index]:
                        event.add_predecessor(
                            local_events[predecessor.event_index].id,
                            predecessor.kind,
                            predecessor.reason,
                        )
            if strict_hivm and scalar_tail is not None:
                event.add_predecessor(scalar_tail, PredecessorKind.SYNC, "HiVM scalar issue order")
            if first_event or (consumed and any(r.attrs.get("channel") in consumed for r in event.reads)):
                self._add_subtask_dependency_predecessors(event, subtask)
                first_event = False
            if fixed_reads:
                self._add_slot_dependencies(event, subtask, fixed_reads, write=False, read_tokens=read_tokens)
            if fixed_writes:
                self._add_slot_dependencies(event, subtask, fixed_writes, write=True,
                                            previous_stage_accesses=previous_stage_accesses)
            self._schedule_event(event)
            self._record_event(event)
            local_events.append(event)
            if strict_hivm and event.resource is not None and event.resource.unit in {CoreUnit.AIC_SCALAR, CoreUnit.AIV_SCALAR}:
                scalar_tail = event.id
            if op.op == "ts.channel_push":
                self._record_channel_ready_marker(op, subtask, loop_env, event_id=event.id)
        if topology_key is not None and topology is None and local_events:
            self._subtask_topologies[topology_key] = self._build_subtask_topology(local_events)

    def _add_slot_dependencies(self, event, subtask, accesses, *, write, read_tokens=(), previous_stage_accesses=None):
        regions = event.writes if write else event.reads
        for region in regions:
            channel = region.attrs.get("channel")
            if channel not in accesses:
                continue
            group = subtask.cv_group if self._graph.channels[channel].bind == "same_cv_group" else None
            key = (channel, group, region.attrs["workspace_slot"])
            token = region.attrs["token"]
            stage = region.attrs.get("stage", 0)
            slot = self._slot_events.get(key)
            if slot is None or slot.token != token:
                # Plan order selects the next owner; data events can still be in flight.
                previous = slot.accesses() if slot else set()
                slot = self._slot_events[key] = _SlotEvents(token, previous)
            if write:
                predecessors = (previous_stage_accesses or {}).get(channel, slot.previous)
                reason = "reuse"
                slot.writes.setdefault(stage, set()).add(event.id)
            else:
                # A consumer waits for the entire token. A producer reading its
                # own output uses normal, range-aware RAW checks inside its task.
                predecessors = slot.previous
                if (channel, token, stage) in read_tokens:
                    # A stage may republish an existing payload without writing
                    # the slot. Its readers inherit the last published writes.
                    writer_stage = stage
                    if stage and stage not in slot.writes:
                        writer_stage = max((s for s in slot.writes if s < stage), default=0)
                    predecessors = slot.writes.get(writer_stage, slot.previous)
                reason = "read"
                slot.reads.add(event.id)
            for predecessor in sorted(predecessors):
                if predecessor != event.id:
                    event.add_predecessor(predecessor, PredecessorKind.SYNC, f"{reason} fixed slot {key}")

    def _add_dynamic_event_predecessors(self, event: Event) -> None:
        """添加dynamic event predecessors相关内容。"""
        if event.resource is not None and event.resource in self._last_by_resource:
            event.add_predecessor(self._last_by_resource[event.resource], PredecessorKind.RESOURCE, "same resource")

    @staticmethod
    def _build_subtask_topology(events: list[Event]) -> _SubTaskTopology:
        """构建subtask topology相关内容。"""
        event_indices = {event.id: index for index, event in enumerate(events)}
        predecessors = []
        for event in events:
            predecessors.append(tuple(
                _TopologyPredecessor(event_indices[pred.event_id], pred.kind, pred.reason)
                for pred in event.predecessors
                if pred.event_id in event_indices
            ))
        return _SubTaskTopology(tuple(predecessors))

    def _record_channel_ready_marker(
        self, op: MirOp, subtask: SubTask, loop_env: dict[str, Any] | None = None, event_id: int | None = None
    ) -> None:
        """记录 (channel, token, producer) 的 ready marker 事件 id.

        取 push 点之前 subtask 的 max-end event (无前置事件则为 None,
        表示 ready 边界在 task 起点, consumer 不需要事件级依赖).
        """
        channel = op.attrs.get("channel")
        if channel is None:
            return
        token = self._eval_region_dim(op.attrs.get("token"), subtask, loop_env)
        if event_id is None:
            event_id = self._subtask_max_end_event.get(subtask.id)
        self._channel_ready_markers[(str(channel), token, subtask.id)] = event_id

    def _add_subtask_dependency_predecessors(self, event: Event, subtask: SubTask):
        """添加subtask dependency predecessors相关内容。"""
        edges_by_src = self._edges_by_dst.get(subtask.id, {})
        for dep_subtask_id in sorted(self._subtask_dependencies.get(subtask.id, set())):
            edges = edges_by_src.get(dep_subtask_id) if edges_by_src else None
            if edges is None:
                # Should only happen for prebuilt/legacy dependency metadata; the
                # normal path has explicit pipe edges for every cross-task dep.
                dep_event_id = self._last_event_by_subtask.get(dep_subtask_id)
                if dep_event_id is not None:
                    event.add_predecessor(dep_event_id, PredecessorKind.SYNC, f"channel dependency from {dep_subtask_id}")
                continue
            for edge in edges:
                # 优先用 producer push 点的 ready marker, 避免 consumer 等待 push 之后
                # 的无关事件 (如 vec1_last 的 softmaxMax 写出). marker 缺失时 fallback
                # 到 producer subtask 最后事件并在 reason 中标记.
                marker_key = (str(edge.channel), edge.token, dep_subtask_id)
                if marker_key in self._channel_ready_markers:
                    marker = self._channel_ready_markers[marker_key]
                    reason = f"channel dependency from {dep_subtask_id}:{edge.channel} (push boundary)"
                else:
                    marker = self._last_event_by_subtask.get(dep_subtask_id)
                    reason = f"channel dependency from {dep_subtask_id}:{edge.channel} (fallback: producer task end)"
                if marker is not None:
                    event.add_predecessor(marker, PredecessorKind.SYNC, reason)

    def _prepare_cache_effect(self, event: Event) -> None:
        """准备cache effect相关内容。"""
        if self._cache_tracker is None:
            return
        if event.attrs.get("_cache_effect") is not None:
            return
        if event.op_code in {TileOpCode.COPY, TileOpCode.DATA_COPY, TileOpCode.DATA_COPY_PAD,
                             TileOpCode.FIXPIPE, TileOpCode.LOAD_DATA}:
            event.attrs["_cache_effect"] = cache_effect_from_event(self, event)
        elif event.op_code in (TileOpCode.MMAD, TileOpCode.GEMM):
            event.attrs["_cache_effect"] = cache_effect_from_mmad(self, event)
        elif event.resource is not None and event.resource.unit == CoreUnit.VEC:
            event.attrs["_cache_effect"] = cache_effect_from_vec(self, event)

    def _add_predecessors(self, event: Event):
        """添加predecessors相关内容。"""
        self._add_sync_predecessors(event)
        if event.resource is not None and event.resource in self._last_by_resource:
            event.add_predecessor(self._last_by_resource[event.resource], PredecessorKind.RESOURCE, "same resource")
        for regions, table, kind, reason in (
            (event.reads, self._dep_writers, PredecessorKind.RAW, 'read after write'),
            (event.writes, self._dep_writers, PredecessorKind.WAW, 'write after write'),
            (event.writes, self._dep_readers, PredecessorKind.WAR, 'write after read'),
        ):
            for region in regions:
                bucket = table.get(region.storage_key)
                if bucket is None:
                    continue
                candidates = bucket.candidates(region) if isinstance(bucket, AccessIndex) else bucket.items()
                for _, prior in candidates:
                    if prior.event_id != event.id and self._may_overlap_same_storage(region, prior.region):
                        event.add_predecessor(prior.event_id, kind, reason)

    @staticmethod
    def _is_pipe_sync(event: Event) -> bool:
        if event.op_code in {TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG}:
            return all(event.attrs.get(key) is not None for key in ('src_unit', 'dst_unit', 'flag_id'))
        return event.op_code == TileOpCode.BARRIER and 'barrier_units' in event.attrs

    @staticmethod
    def _hivm_flag_key(event: Event) -> tuple:
        return (event.subtask_id, event.attrs.get("src_unit"), event.attrs.get("dst_unit"),
                event.attrs.get("flag_id"))

    def _add_hivm_pipe_predecessors(self, event: Event) -> None:
        # Pipe-qualified HiVM synchronization is local to the named pipelines.
        # A signal is timestamped after its source pipeline completes; waiting
        # constrains only the destination pipeline, preserving double buffering.
        task = event.subtask_id
        global_sync = self._last_sync_by_subtask.get(task)
        if global_sync is not None:
            event.add_predecessor(global_sync, PredecessorKind.SYNC, "global synchronization")
        if event.op_code == TileOpCode.SET_FLAG:
            units = [event.attrs.get("src_unit")]
        elif event.op_code == TileOpCode.BARRIER:
            units = event.attrs.get("barrier_units") or []
        else:
            units = [event.attrs.get("dst_unit")]
        for unit in units:
            fence = self._hivm_pipe_fences.get((task, unit))
            if fence is not None:
                event.add_predecessor(fence, PredecessorKind.SYNC, "pipeline fence")
            if event.op_code in {TileOpCode.SET_FLAG, TileOpCode.BARRIER}:
                for resource, predecessor in self._last_by_resource.items():
                    if (resource.unit == unit
                        and resource.cv_group == event.attrs.get("cv_group")
                        and resource.lane == event.attrs.get("aiv_lane")):
                        event.add_predecessor(predecessor, PredecessorKind.SYNC, "source pipeline completion")
        if event.op_code == TileOpCode.WAIT_FLAG:
            signal = self._hivm_local_flags.get(self._hivm_flag_key(event))
            if signal is not None:
                event.add_predecessor(signal, PredecessorKind.SYNC, "matching pipeline flag")

    def _add_sync_predecessors(self, event: Event):
        """添加sync predecessors相关内容。"""
        if event.subtask_id is None:
            return
        if event.attrs.get('hivm_cross_sync_managed'):
            return
        if self._is_pipe_sync(event):
            self._add_hivm_pipe_predecessors(event)
            return
        if event.resource is not None:
            fence = self._hivm_pipe_fences.get((event.subtask_id, event.resource.unit))
            if fence is not None:
                event.add_predecessor(fence, PredecessorKind.SYNC, "destination pipeline fence")
        if event.op_code in {TileOpCode.BARRIER, TileOpCode.SYNC_ALL} | _STATE_SYNC_OPCODES:
            # Wait only for the latest-finishing prior event in this subtask (max-end);
            # earliest-start is identical to depending on every prior event, at O(1) cost.
            max_end_event = self._subtask_max_end_event.get(event.subtask_id)
            if max_end_event is not None:
                event.add_predecessor(max_end_event, PredecessorKind.SYNC, "barrier (subtask max-end)")
            return
        last_sync_event = self._last_sync_by_subtask.get(event.subtask_id)
        if last_sync_event is not None:
            event.add_predecessor(last_sync_event, PredecessorKind.SYNC, "sync predecessor")
        if event.op_code == TileOpCode.WAIT_FLAG:
            flag_id = event.attrs.get("flag_id")
            if flag_id is not None and flag_id in self._flag_events:
                event.add_predecessor(self._flag_events[flag_id], PredecessorKind.SYNC, f"wait flag {flag_id}")

    def _schedule_event(self, event: Event):
        """调度event相关内容。"""
        pred_ready = 0.0
        for pred in event.predecessors:
            pred_ready = max(pred_ready, self._timings[pred.event_id].end)
        resource_ready = self._resource_ready.get(event.resource, 0.0) if event.resource is not None else 0.0
        earliest = max(pred_ready, resource_ready, event.attrs.get("_schedule_not_before", 0.0))
        # 计算命中率，写入 event。SDCM 调度器保证此处按模拟时间调用。
        self._before_event_duration(event, earliest)
        duration_result = self._duration(event)
        event.attrs["_unit_latency"] = duration_result.unit_latency
        event.attrs["_data_transfer"] = duration_result.data_transfer
        event.attrs["_small_pkt_transfer"] = duration_result.small_pkt_transfer
        event.attrs["_cycles"] = duration_result.cycles
        event.attrs["_costmodel"] = duration_result.costmodel
        self._prepare_cache_effect(event)
        start = self._resolve_cache_start(event, earliest)
        duration_result = self._apply_vector_chain_model(event, duration_result, start, resource_ready)
        duration = duration_result.latency
        event.attrs["_unit_latency"] = duration_result.unit_latency
        event.attrs["_cycles"] = duration_result.cycles
        end = start + duration
        self._apply_cache_effect(event, start, end)
        self._timings[event.id] = EventTiming(event.id, start, end, duration)
        if event.resource is not None:
            self._resource_ready[event.resource] = end
        self._record_vector_chain_tail(event, start, resource_ready)
        # F4: per-event Event retention + result aggregation moved to _record_event.

    def _apply_vector_chain_model(self, event: Event, duration_result, start: float, resource_ready: float):
        """应用vector chain model相关内容。"""
        if not self._vector_chain_enabled(event):
            return duration_result
        if not self._can_continue_vector_chain(event, start, resource_ready):
            return duration_result
        overlap_cycles = self._vector_chain_overlap_cycles()
        if overlap_cycles <= 0:
            return duration_result
        cycles = float(duration_result.cycles or 0.0)
        if cycles <= 0:
            arc_config = getattr(self.duration_provider, "arc_config", None)
            clock = float(getattr(arc_config, "aiv_clock_freq", 0.0) or 0.0)
            cycles = float(duration_result.latency or 0.0) * clock
        if cycles <= 0:
            return duration_result
        adjusted_cycles = max(0.0, cycles - min(float(overlap_cycles), cycles))
        if adjusted_cycles == cycles:
            return duration_result
        arc_config = getattr(self.duration_provider, "arc_config", None)
        clock = float(getattr(arc_config, "aiv_clock_freq", 0.0) or 0.0)
        if clock <= 0:
            return duration_result
        scale = adjusted_cycles / cycles
        adjusted_latency = float(duration_result.latency or 0.0) * scale
        duration_result.latency = adjusted_latency
        duration_result.cycles = adjusted_cycles
        duration_result.unit_latency = {
            unit: (adjusted_latency if unit == CoreUnit.VEC else value)
            for unit, value in (duration_result.unit_latency or {}).items()
        }
        event.attrs["_vector_chain"] = {
            "enabled": True,
            "overlap_cycles": float(overlap_cycles),
            "raw_cycles": cycles,
            "adjusted_cycles": adjusted_cycles,
        }
        return duration_result

    def _vector_chain_enabled(self, event: Event) -> bool:
        """处理 `_vector_chain_enabled` 的职责。"""
        if event.resource is None or event.resource.unit != CoreUnit.VEC:
            return False
        eval_config = getattr(getattr(self.duration_provider, "backend_config", None), "eval_config", None)
        if not getattr(eval_config, "enable_vector_chain_model", False):
            return False
        return self._vector_chain_overlap_cycles() > 0

    def _vector_chain_overlap_cycles(self) -> float:
        """处理 `_vector_chain_overlap_cycles` 的职责。"""
        arc_config = getattr(self.duration_provider, "arc_config", None)
        models = getattr(arc_config, "performance_models", {}) or {}
        chain_model = (models.get("vector", {}) or {}).get("chain_model", {}) or {}
        return float(chain_model.get("pipeline_overlap_cycles", 0.0) or 0.0)

    def _can_continue_vector_chain(self, event: Event, start: float, resource_ready: float) -> bool:
        """处理 `_can_continue_vector_chain` 的职责。"""
        if event.resource is None:
            return False
        if event.resource not in self._vector_chain_tail:
            return False
        # A gap means another dependency delayed the vector pipe; treat that as a
        # new chain so startup overlap is not applied across blocked regions.
        return abs(float(start) - float(resource_ready or 0.0)) <= 1e-12

    def _record_vector_chain_tail(self, event: Event, start: float, resource_ready: float) -> None:
        """记录vector chain tail相关内容。"""
        if event.resource is None:
            return
        if self._vector_chain_enabled(event):
            self._vector_chain_tail[event.resource] = event.id
        elif event.resource.unit == CoreUnit.VEC:
            self._vector_chain_tail.pop(event.resource, None)

    def _resolve_cache_start(self, event: Event, earliest: float) -> float:
        """解析cache start相关内容。"""
        if self.cache_mode != CacheMode.ENFORCE or self._cache_tracker is None:
            return earliest
        effect = event.attrs.get("_cache_effect")
        if not effect or not effect.dst_reserve:
            return earliest
        start = earliest
        for cache_id, _key, size in effect.dst_reserve:
            if size <= 0:
                continue
            cache_start = start
            while not self._cache_tracker.can_reserve(cache_id, size, start):
                release_time = self._cache_tracker.next_release_time(cache_id, start)
                if release_time is None:
                    self._cache_tracker.record_overflow()
                    live_keys = [
                        entry.key for entry in self._cache_tracker.entries.values()
                        if entry.cache_id == cache_id
                    ]
                    raise CacheCapacityDeadlock(
                        f"cache capacity deadlock for {cache_id.mem_loc.value} at event {event.id} "
                        f"(subtask {event.subtask_id}): required={size}, "
                        f"used={self._cache_tracker.occupancy_at(cache_id, start)}, "
                        f"capacity={self._cache_tracker.capacity_for(cache_id)}",
                        event_id=event.id,
                        subtask_id=event.subtask_id,
                        cache_id=cache_id,
                        required=size,
                        used=self._cache_tracker.occupancy_at(cache_id, start),
                        reserved=0,
                        capacity=self._cache_tracker.capacity_for(cache_id),
                        live_keys=live_keys,
                    )
                start = max(start, release_time)
            waited = start - cache_start
            if waited > 0:
                self._cache_tracker.record_wait(cache_id, waited)
        return start

    def _apply_cache_effect(self, event: Event, start: float, end: float) -> None:
        """应用cache effect相关内容。"""
        if self._cache_tracker is None:
            return
        effect = event.attrs.get("_cache_effect")
        if not effect:
            return
        for cache_id, key, size in effect.dst_reserve:
            if size <= 0:
                continue
            self._cache_tracker.reserve(key, cache_id, size, event.id, start)
            self._cache_tracker.commit(key, start)
        if effect.l0c_key is not None:
            self._cache_tracker.seen_l0c_keys.add(effect.l0c_key)
        for _cache_id, key, _size in effect.src_release:
            self._cache_tracker.release(key, end, event.id)

    @staticmethod
    def _offset_key(region: TensorRegion) -> tuple | None:
        """处理 `_offset_key` 的职责。"""
        offsets = region.attrs.get("hivm_dependency_view", {}).get("offsets", region.offsets)
        return tuple(offsets) if all(type(v) is int for v in offsets) else None

    @staticmethod
    def _may_overlap_same_storage(a: TensorRegion, b: TensorRegion) -> bool:
        """处理 `_may_overlap_same_storage` 的职责。"""
        if "gm_dependency_spans" in a.attrs or "gm_dependency_spans" in b.attrs:
            av, bv = a.attrs.get("gm_dependency_spans"), b.attrs.get("gm_dependency_spans")
            return True if av is None or bv is None else spans_overlap(av, bv)
        av = a.attrs.get("hivm_dependency_view", {"offsets": a.offsets, "sizes": a.sizes})
        bv = b.attrs.get("hivm_dependency_view", {"offsets": b.offsets, "sizes": b.sizes})
        if len(av["sizes"]) != len(bv["sizes"]):
            return True
        for offset_a, size_a, offset_b, size_b in zip(av["offsets"], av["sizes"], bv["offsets"], bv["sizes"]):
            if (
                not isinstance(offset_a, int)
                or not isinstance(size_a, int)
                or not isinstance(offset_b, int)
                or not isinstance(size_b, int)
            ):
                return True
            if offset_a + size_a <= offset_b or offset_b + size_b <= offset_a:
                return False
        return True

    @staticmethod
    def _dependency_key(region: TensorRegion):
        if "gm_dependency_spans" in region.attrs:
            spans = region.attrs["gm_dependency_spans"]
            return ("gm_bytes", spans) if spans is not None else None
        view = region.attrs.get("hivm_dependency_view", {"offsets": region.offsets, "sizes": region.sizes})
        offsets, sizes = tuple(view["offsets"]), tuple(view["sizes"])
        return (offsets, sizes) if all(type(v) is int for v in (*offsets, *sizes)) else None

    @staticmethod
    def _covers_region(outer: TensorRegion, inner: TensorRegion) -> bool:
        if "gm_dependency_spans" in outer.attrs or "gm_dependency_spans" in inner.attrs:
            a, b = outer.attrs.get("gm_dependency_spans"), inner.attrs.get("gm_dependency_spans")
            return a is not None and b is not None and spans_cover(a, b)
        a = outer.attrs.get("hivm_dependency_view", {"offsets": outer.offsets, "sizes": outer.sizes})
        b = inner.attrs.get("hivm_dependency_view", {"offsets": inner.offsets, "sizes": inner.sizes})
        return len(a["sizes"]) == len(b["sizes"]) and all(
            all(type(v) is int for v in (ao, an, bo, bn)) and ao <= bo and ao + an >= bo + bn
            for ao, an, bo, bn in zip(a["offsets"], a["sizes"], b["offsets"], b["sizes"]))

    def _keep_max_end(self, bucket: dict, offset_key, region: TensorRegion, event_id: int) -> None:
        """处理 `_keep_max_end` 的职责。"""
        if offset_key is None:
            offset_key = ("unresolved", event_id, id(region))
        cur = bucket.get(offset_key)
        if cur is None or self._timings[event_id].end >= self._timings[cur.event_id].end:
            bucket[offset_key] = _RegionAccess(event_id, region)

    def _register_read(self, region: TensorRegion, event_id: int) -> None:
        # Pending readers: keep the latest completion per exact footprint.
        """注册read相关内容。"""
        self._keep_max_end(self._dep_readers.setdefault(region.storage_key, AccessIndex()), self._dependency_key(region), region, event_id)

    def _register_write(self, region: TensorRegion, event_id: int) -> None:
        # Same-origin views of different extents are distinct footprints;
        # replacing a smaller view must not hide hazards in the old tail.
        """注册write相关内容。"""
        writers = self._dep_writers.setdefault(region.storage_key, AccessIndex())
        # WAW completion edges were attached before registration. A fully
        # covered writer is now represented transitively by this write.
        for key, previous in list(writers.candidates(region)):
            if self._covers_region(region, previous.region):
                del writers[key]
        self._keep_max_end(writers, self._dependency_key(region), region, event_id)
        # WAR predecessors were already attached in _add_predecessors. Retire only the
        # readers fully covered by this write. A partially consumed reader must
        # remain pending for future writes to the rest of its footprint.
        readers = self._dep_readers.get(region.storage_key)
        if readers is None:
            return
        for offset_key, reader in list(readers.candidates(region)):
            if self._covers_region(region, reader.region):
                del readers[offset_key]
        if not readers:
            self._dep_readers.pop(region.storage_key, None)

    def _duration(self, event: Event):
        """处理 `_duration` 的职责。"""
        provider = self.duration_provider or DefaultDurationProvider(self.default_duration)
        return provider.estimate(event)

    def _subtask_edges(self) -> list[dict[str, Any]]:
        """处理 `_subtask_edges` 的职责。"""
        if self._graph is None:
            return []
        edges: list[dict[str, Any]] = []
        for edge in self._graph.edges:
            edges.append({
                "src": edge.src,
                "dst": edge.dst,
                "channel": edge.channel,
                "token": edge.token,
                "stage": edge.stage,
            })
        return edges

    def _resource_key(self, resource: ResourceId | None) -> str | None:
        """处理 `_resource_key` 的职责。"""
        if resource is None:
            return None
        cached = self._resource_key_cache.get(resource)
        if cached is not None:
            return cached
        parts = [resource.unit.desc]
        if resource.cv_group is not None:
            parts.append(f"cv{resource.cv_group}")
        if resource.lane is not None:
            parts.append(f"lane{resource.lane}")
        if resource.physical_core is not None:
            parts.append(f"core{resource.physical_core}")
        key = ":".join(parts)
        self._resource_key_cache[resource] = key
        return key

    def _static_int(
        self,
        value: Any,
        default: int,
        subtask: SubTask | None = None,
        loop_env: dict[str, Any] | None = None,
    ) -> int:
        """处理 `_static_int` 的职责。"""
        if isinstance(value, int) and not isinstance(value, bool):
            return value
        env = {}
        if subtask is not None:
            env.update(subtask.index_env)
        env.update(loop_env or {})
        resolved = self.symbols.merged(env).resolve(value)
        if subtask is not None and subtask.task_attrs.get('hivm_strict_semantics'):
            if not isinstance(resolved, int) or isinstance(resolved, bool):
                raise ValueError(f'Unresolved HiVM loop bound in {subtask.id}: {str(value)[:512]}')
        return resolved if isinstance(resolved, int) and not isinstance(resolved, bool) else default
