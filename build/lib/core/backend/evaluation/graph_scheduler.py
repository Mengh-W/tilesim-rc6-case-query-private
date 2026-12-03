# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-independent graph preparation followed by one chronological timing pass.

Preparation has no simulated durations. Barrier/push boundaries therefore keep
dependency frontiers, and WAR keeps readers per resource instead of a guessed
latest-finishing reader. The ordinary streaming evaluator is unchanged.
"""
from collections import defaultdict
from core.backend.evaluation.access_index import AccessIndex
import heapq
import time

from core.backend.evaluation.evaluator import EventEvaluator, _RegionAccess
from core.backend.evaluation.event_recording import STATE_SYNC_OPCODES
from core.backend.evaluation.cache_tracker import CacheMode
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.event_view import PredecessorKind


class GraphEventEvaluator(EventEvaluator):
    def _reset_runtime_state(self):
        super()._reset_runtime_state()
        self._preparing_events = True
        self._pending_events = {}
        self._frontiers = defaultdict(set)
        self._push_frontiers = {}
        self.online_profile = {}

    def _topology_key(self, subtask):
        # Prepared frontiers are structural. Do not reuse timing-selected sync
        # predecessors from the streaming evaluator's topology cache.
        return None

    def _eval_subtask_exact(self, subtask):
        self._preparing_subtask = subtask
        super()._eval_subtask_exact(subtask)

    def _add_predecessors(self, event):
        super()._add_predecessors(event)
        subtask = getattr(self, "_preparing_subtask", None)
        if subtask is not None and not any(
            self._pending_events[p.event_id].subtask_id == subtask.id
            for p in event.predecessors
        ):
            # Every independent root must observe the input channel boundary,
            # not just the first syntactically emitted event of this subtask.
            self._add_subtask_dependency_predecessors(event, subtask)

    def _schedule_event(self, event):
        if self._preparing_events:
            self.duration_provider.prepare(event)
            self._pending_events[event.id] = event
        else:
            super()._schedule_event(event)

    def _before_event_duration(self, event, start):
        self.duration_provider.on_start(event, start)

    def _record_event(self, event):
        if not self._preparing_events:
            self._accumulate_result(event, self._timings[event.id])
            if self.retain_trace:
                row = self._trace_row(event, self._timings[event.id])
                if "_l2_accesses" in event.attrs:
                    row["l2_cache"] = event.attrs["_l2_accesses"]
                self._trace_records.append(row)
            if self.retain_events:
                self._events.append(event)
            return
        if event.resource is not None:
            self._last_by_resource[event.resource] = event.id
        for region in event.reads:
            self._register_read(region, event.id)
        for region in event.writes:
            self._register_write(region, event.id)
        if event.subtask_id is not None:
            self._last_event_by_subtask[event.subtask_id] = event.id
            frontier = self._frontiers[event.subtask_id]
            frontier.difference_update(p.event_id for p in event.predecessors)
            frontier.add(event.id)
            if event.attrs.get("hivm_cross_sync_managed"):
                pass  # Cooperative MIX execution owns directed cross-core tokens.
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

    def _keep_max_end(self, bucket, offset_key, region, event_id):
        # Writers to the same footprint already have a WAW dependency, so the last
        # writer dominates earlier ones without consulting any duration.
        if offset_key is None:
            offset_key = ("unresolved", event_id, id(region))
        bucket[offset_key] = _RegionAccess(event_id, region)

    def _register_read(self, region, event_id):
        event = self._pending_events[event_id]
        # Same-resource readers are serialized; readers on different resources
        # must both survive until a write consumes them (completion is unknown).
        footprint = self._dependency_key(region)
        key = (footprint, event.resource if footprint is not None and event.resource is not None else event_id)
        self._dep_readers.setdefault(region.storage_key, AccessIndex())[key] = _RegionAccess(event_id, region)

    def _add_sync_predecessors(self, event):
        if event.attrs.get("hivm_cross_sync_managed") or self._is_pipe_sync(event):
            super()._add_sync_predecessors(event)
            return
        if event.op_code in {TileOpCode.BARRIER, TileOpCode.SYNC_ALL} | STATE_SYNC_OPCODES:
            for predecessor in sorted(self._frontiers[event.subtask_id]):
                event.add_predecessor(predecessor, PredecessorKind.SYNC, "barrier dependency frontier")
        else:
            super()._add_sync_predecessors(event)

    def _record_channel_ready_marker(self, op, subtask, loop_env=None, event_id=None):
        channel = op.attrs.get("channel")
        if channel is not None:
            token = self._eval_region_dim(op.attrs.get("token"), subtask, loop_env)
            frontier = (event_id,) if event_id is not None else tuple(sorted(self._frontiers[subtask.id]))
            self._push_frontiers[(str(channel), token, subtask.id)] = frontier

    def _add_subtask_dependency_predecessors(self, event, subtask):
        edges_by_src = self._edges_by_dst.get(subtask.id, {})
        for source in sorted(self._subtask_dependencies.get(subtask.id, set())):
            edges = edges_by_src.get(source)
            frontiers = [self._frontiers[source]] if edges is None else [
                self._push_frontiers.get((str(edge.channel), edge.token, source), self._frontiers[source])
                for edge in edges]
            for frontier in frontiers:
                for predecessor in sorted(frontier):
                    event.add_predecessor(predecessor, PredecessorKind.SYNC, f"channel dependency frontier from {source}")

    def _ready_start(self, event, start):
        return start

    def _predecessor_ready(self, predecessor):
        return self._timings[predecessor.event_id].end

    def _finish_event_preparation(self):
        started = time.perf_counter()
        if hasattr(self.duration_provider, "prepare_shared"):
            self.duration_provider.prepare_shared(self)
        self.duration_provider.initialize_history()
        self.online_profile["graph_prepare_history_s"] = time.perf_counter() - started
        self._preparing_events = False
        self._dep_readers.clear()
        self._dep_writers.clear()
        self._frontiers.clear()
        self._push_frontiers.clear()
        started = time.perf_counter()
        events = self._pending_events
        successors = defaultdict(list)
        remaining = {}
        ready_time = defaultdict(float)
        ready = []
        for event in events.values():
            predecessors = {p.event_id for p in event.predecessors}
            remaining[event.id] = len(predecessors)
            for predecessor in predecessors:
                if predecessor not in events:
                    raise ValueError(f"Event graph {event.id}: missing predecessor {predecessor}")
                successors[predecessor].append(event.id)
            if not predecessors:
                heapq.heappush(ready, (0.0, event.id))
        processed = 0
        blocked = []
        while ready:
            start, event_id = heapq.heappop(ready)
            event = events[event_id]
            actual_start = self._ready_start(event, start)
            if actual_start is None:
                blocked.append((start, event_id))
                continue
            if actual_start > start:
                heapq.heappush(ready, (actual_start, event_id))
                continue
            event.attrs["_schedule_not_before"] = start
            self._schedule_event(event)
            timing = self._timings[event_id]
            if timing.start != start:
                raise ValueError(f"Event graph ready queue disagrees with event {event_id} start")
            self._record_event(event)
            processed += 1
            for blocked_start, blocked_id in blocked:
                heapq.heappush(ready, (max(start, blocked_start), blocked_id))
            blocked.clear()
            for successor in successors.pop(event_id, ()):
                release = max(self._predecessor_ready(p) for p in events[successor].predecessors
                              if p.event_id == event_id)
                ready_time[successor] = max(ready_time[successor], release)
                remaining[successor] -= 1
                if remaining[successor] == 0:
                    heapq.heappush(ready, (ready_time.pop(successor), successor))
        if blocked:
            start, event_id = blocked[0]
            # Emit the normal capacity diagnostic only after all schedulable
            # consumers have had a chance to release their buffers.
            self._resolve_cache_start(events[event_id], start)
            raise ValueError("COPY capacity scheduling cannot make progress")
        if processed != len(events):
            raise ValueError("Event graph dependency graph contains a cycle")
        self.online_profile["graph_schedule_s"] = time.perf_counter() - started
        self.online_profile["graph_event_count"] = processed
        self.online_profile["graph_dependency_count"] = sum(len({p.event_id for p in e.predecessors}) for e in events.values())
        events.clear()
