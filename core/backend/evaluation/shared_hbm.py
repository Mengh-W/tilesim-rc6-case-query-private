"""COPY scheduling with an aggregate HBM R/W constraint.

Keep native startup/service curves and per-pipeline FIFO order. Only issued
pipeline heads consume HBM. Between issue/service/completion boundaries their
rates are constant, so remaining work is advanced analytically. No other core,
packet, bank or memory-controller state is instantiated.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, replace
from enum import Enum
import heapq
import math
import time

from core.backend.evaluation.copy_overlap import CopyOverlapEvaluator
from core.common.entity import CoreType, MemLoc
from core.frontend.ir.mir.event_view import EventTiming, PredecessorKind


# HBM capacity and reports use decimal GB/s. Service volumes are bytes and
# the scheduler clock uses microseconds.
_BYTES_PER_US_PER_GBS = 1000.0


class _Direction(Enum):
    READ = "read"
    WRITE = "write"


class _Channel(Enum):
    READ = "read"
    AIC_WRITE = "aic_write"
    AIV_WRITE = "aiv_write"


@dataclass
class Service:
    direction: _Direction | None
    bytes: float  # HBM bytes moved by this event.
    native_us: float
    remaining_us: float  # Work at the native curve's service rate.


@dataclass
class CopyJob:
    event: object
    result: object
    issue: float
    eligible: float
    native_service: float
    services: deque
    start: float | None = None


class FullCoreHBMEvaluator(CopyOverlapEvaluator):
    """Independent clocks and HBM requests for every explicitly mapped core group."""

    def _set_active_core_counts(self, graph):
        super()._set_active_core_counts(graph)
        if any(t.task_attrs.get("hivm_shared_state") for t in graph.subtasks):
            raise ValueError(
                "full-core shared_hbm does not support HiVM shared-state launches"
            )

    def _pool_of(self, job):
        direction = job.services[0].direction
        if direction is None:
            return None
        resource = job.event.resource
        if direction == _Direction.READ:
            channel = _Channel.READ
        elif resource.unit.core_type == CoreType.AIV:
            channel = _Channel.AIV_WRITE
        else:
            channel = _Channel.AIC_WRITE
        return resource.cv_group, channel

    def _pool_capacities(self, events, config):
        groups = {e.resource.cv_group for e in events.values() if e.resource is not None}
        if None in groups:
            raise ValueError("full-core shared_hbm requires an explicit cv_group")
        channels = {
            _Channel.READ: (_Direction.READ, config.group_read_capacity_GBs),
            _Channel.AIC_WRITE: (_Direction.WRITE, config.aic_write_capacity_GBs),
            _Channel.AIV_WRITE: (_Direction.WRITE, config.aiv_write_capacity_GBs),
        }
        return {(group, channel): spec for group in sorted(groups) for channel, spec in channels.items()}

    def _copy_job(self, event, now):
        self._before_event_duration(event, now)
        result = self._duration(event)
        if any(
            MemLoc.GM in path and size > 0
            for path, size in result.data_transfer.items()
        ) and not result.costmodel.get("transfer_instructions"):
            raise ValueError(
                f"shared_hbm event {event.id} ({event.op_code.value}) requires physical descriptors for GM traffic"
            )
        performance = self.duration_provider.arc_config.performance
        parts = []
        read_bytes = write_bytes = 0.0
        if any(
            MemLoc(inst["src_mem"]) == MemLoc.GM == MemLoc(inst["dst_mem"])
            for inst in result.costmodel.get("transfer_instructions", ())
        ):
            raise ValueError(
                f"shared_hbm event {event.id} ({event.op_code.value}) requires GM-to-GM copies "
                "to be lowered into read and write transfers"
            )
        global_hit = getattr(performance, "l2_hit_rate", None)
        for size, request in self._transfer_requests(event, result):
            h = request.l2_hit_probability
            if global_hit is not None and h is not None:
                # The bandwidth predictor applies the global hit rate itself.
                request = replace(request, l2_hit_probability=None)
            duration = performance.copy_service_us(request)
            direction, volume = None, 0.0
            if request.src_mem == MemLoc.GM:
                hit = global_hit if h is None else h
                direction, volume = _Direction.READ, size * (1 - (hit or 0.0))
                read_bytes += volume
            elif request.dst_mem == MemLoc.GM:
                # Explicit GM stores are write-through traffic in this model.
                # L2 stores are local; dirty eviction/write allocation is not modeled.
                direction, volume = _Direction.WRITE, size
                write_bytes += volume
            if duration <= 0 and volume:
                raise ValueError(
                    "positive HBM traffic requires positive native service time"
                )
            parts.append(
                Service(direction if volume else None, volume, duration, duration)
            )
        service = self._service_duration(event, result)
        described = sum(p.native_us for p in parts)
        if described > service:
            # A compound API can overlap internal instruction costs. Retain its
            # native total, apportioning that total over ordered physical moves.
            for p in parts:
                p.native_us *= service / described
                p.remaining_us = p.native_us
        elif service > described:
            parts.append(Service(None, 0.0, service - described, service - described))
        if any(p.bytes and p.native_us <= 0 for p in parts):
            raise ValueError("positive HBM traffic requires positive COPY service time")
        event.attrs["_shared_hbm"] = dict(
            replicas=1,
            read_bytes=read_bytes,
            write_bytes=write_bytes,
            native_service_us=service,
            write_policy="explicit_GM_write_through",
            partial_hit_model="uniform_miss_bytes_over_native_service",
        )
        self.hbm_summary["read_bytes"] += read_bytes
        self.hbm_summary["write_bytes"] += write_bytes
        job = CopyJob(
            event, result, now, now + (result.latency - service), service, deque(parts)
        )
        self._cache_phase(event, now, reserve=True)
        return job

    def _cache_phase(self, event, now, *, reserve):
        effect = event.attrs.get("_cache_effect")
        if effect is None or self._cache_tracker is None:
            return
        phase_effect = (
            replace(effect, src_release=[])
            if reserve
            else replace(effect, dst_reserve=[])
        )
        phase_event = replace(event, attrs={**event.attrs, "_cache_effect": phase_effect})
        self._apply_cache_effect(phase_event, now, now)

    def _complete_copy(self, job, now):
        event, result = job.event, job.result
        service = now - job.start
        clock = result.cycles / result.latency if result.latency else 0.0
        event.attrs.update(
            _data_transfer=result.data_transfer,
            _small_pkt_transfer=result.small_pkt_transfer,
            _unit_latency={event.resource.unit: service},
            _cycles=service * clock,
            _costmodel={
                **result.costmodel,
                "status": "approximation",
                "model_status": "all_group_shared_hbm",
                "status_reason": "aggregate and independent per-group read/AIC-write/AIV-write caps; proportional native demand",
            },
        )
        event.attrs["_shared_hbm"]["contention_us"] = max(
            0.0, service - job.native_service
        )
        event.attrs["_copy_pipeline"] = dict(
            issue_us=job.issue,
            issue_interval_us=0.0,
            original_completion_us=result.latency,
            delay_us=job.eligible - job.issue,
            service_us=service,
            service_start_us=job.start,
            service_end_us=now,
            completion_us=now,
            queue_wait_us=job.start - job.eligible,
            accounting="service including HBM contention; trace is request lifetime",
        )
        self._timings[event.id] = EventTiming(event.id, job.issue, now, now - job.issue)
        self._resource_ready[event.resource] = now
        self._cache_phase(event, now, reserve=False)
        self._record_event(event)

    def _finish_event_preparation(self):
        self._prepare_copy_order()
        started = time.perf_counter()
        if hasattr(self.duration_provider, "prepare_shared"):
            self.duration_provider.prepare_shared(self)
        self.duration_provider.initialize_history()
        self._preparing_events = False
        self._dep_readers.clear()
        self._dep_writers.clear()
        self._frontiers.clear()
        self._push_frontiers.clear()
        self.online_profile["graph_prepare_history_s"] = time.perf_counter() - started
        events = self._pending_events
        config = self.duration_provider.arc_config.performance.shared_hbm
        pool_caps = self._pool_capacities(events, config)
        labels = {key: f"{key[0]}:{key[1].value}" for key in pool_caps}

        self.hbm_summary = dict(
            capacity_GBs=config.capacity_GBs,
            allocation=config.allocation,
            group_pool_capacity_GBs={labels[key]: limit for key, (_, limit) in pool_caps.items()},
            group_scope="1AIC+2AIV",
            peak_group_pool_GBs=dict.fromkeys(labels.values(), 0.0),
            group_pool_cap_active_us=dict.fromkeys(labels.values(), 0.0),
            scope="all_groups",
            replica_phase="none",
            group_selection="all_explicit_groups",
            active_aic_cores=self._active_aic_core_count,
            active_aiv_cores=self._active_aiv_core_count,
            read_bytes=0.0,
            write_bytes=0.0,
            served_read_bytes=0.0,
            served_write_bytes=0.0,
            peak_total_GBs=0.0,
            concurrent_us=0.0,
        )
        if self.retain_trace:
            self.hbm_summary["intervals"] = []
        capacity = config.capacity_GBs * _BYTES_PER_US_PER_GBS
        issue_successors, done_successors = defaultdict(list), defaultdict(list)
        remaining = {}
        ready, fixed = [], []
        ready_time = defaultdict(float)
        for e in events.values():
            by_source = defaultdict(list)
            for p in e.predecessors:
                if p.event_id not in events:
                    raise ValueError(f"Event graph {e.id}: missing predecessor {p.event_id}")
                by_source[p.event_id].append(p)
            remaining[e.id] = len(by_source)
            for source, ps in by_source.items():
                successors = (
                    issue_successors
                    if all(p.kind == PredecessorKind.ISSUE for p in ps)
                    else done_successors
                )
                successors[source].append(e.id)
            if not by_source:
                heapq.heappush(ready, (0.0, e.id))

        def release(successors, event_id, now):
            for target in successors.pop(event_id, ()):
                ready_time[target] = max(ready_time[target], now)
                remaining[target] -= 1
                if not remaining[target]:
                    heapq.heappush(ready, (ready_time.pop(target), target))

        queues, active = defaultdict(deque), {}
        blocked = []

        def retry_blocked(now):
            for event_id in blocked:
                heapq.heappush(ready, (now, event_id))
            blocked.clear()

        now, completed = 0.0, 0
        started = time.perf_counter()
        while completed < len(events):
            # Completion edges are released only after all bytes have moved.
            while fixed and fixed[0][0] <= now:
                _, event_id = heapq.heappop(fixed)
                release(done_successors, event_id, now)
                completed += 1
            for resource, job in list(active.items()):
                while job.services and job.services[0].remaining_us <= 0:
                    job.services.popleft()
                if not job.services:
                    self._complete_copy(job, now)
                    release(done_successors, job.event.id, now)
                    queues[resource].popleft()
                    del active[resource]
                    completed += 1
            retry_blocked(now)
            while ready and ready[0][0] <= now:
                _, event_id = heapq.heappop(ready)
                event = events[event_id]
                actual = self._ready_start(event, now)
                if actual is None:
                    blocked.append(event_id)
                    continue
                if actual > now:
                    heapq.heappush(ready, (actual, event_id))
                    continue
                event.attrs["_schedule_not_before"] = now
                if event_id in self._overlap_events:
                    queues[event.resource].append(self._copy_job(event, now))
                else:
                    self._schedule_event(event)
                    timing = self._timings[event_id]
                    if timing.start != now:
                        raise ValueError(f"Event graph ready queue disagrees with event {event_id} start")
                    if any(
                        MemLoc.GM in path and size > 0
                        for path, size in event.attrs.get("_data_transfer", {}).items()
                    ):
                        raise ValueError(
                            f"shared_hbm event {event.id} ({event.op_code.value}) requires "
                            "explicit transfer events for composite GM traffic"
                        )
                    self._record_event(event)
                    heapq.heappush(fixed, (timing.end, event_id))
                release(issue_successors, event_id, now)
                retry_blocked(now)
            next_times = [
                ready[0][0] if ready else math.inf,
                fixed[0][0] if fixed else math.inf,
            ]
            for resource, queue in queues.items():
                if not queue or resource in active:
                    continue
                job = queue[0]
                eligible = max(job.eligible, self._resource_ready.get(resource, 0.0))
                if eligible <= now:
                    job.start = now
                    active[resource] = job
                else:
                    next_times.append(eligible)
            if any(
                not job.services or job.services[0].remaining_us <= 0
                for job in active.values()
            ):
                continue
            demand = {
                d: sum(
                    j.services[0].bytes / j.services[0].native_us
                    for j in active.values()
                    if j.services[0].direction == d
                )
                for d in _Direction
            }
            directions = sum(value > 0 for value in demand.values())
            # Each explicitly mapped job contributes its own demand once.
            pools = {}
            for key, (direction, limit) in pool_caps.items():
                pool_demand = sum(
                    job.services[0].bytes / job.services[0].native_us
                    for job in active.values() if self._pool_of(job) == key
                )
                demand_GBs = pool_demand / _BYTES_PER_US_PER_GBS
                local_scale = (
                    min(1.0, limit * _BYTES_PER_US_PER_GBS / pool_demand)
                    if limit is not None and pool_demand
                    else 1.0
                )
                pools[key] = dict(
                    direction=direction.value,
                    capacity_GBs=limit,
                    group_demand_GBs=demand_GBs,
                    aggregate_demand_GBs=demand_GBs,
                    local_scale=local_scale,
                )
            # First constrain each local path, then share the chip cap among
            # the remaining demands. A locally capped path cannot slow another
            # independent path unless their chip-wide sum exceeds capacity.
            capped_demand = (
                sum(demand.values())
                if all(x["local_scale"] == 1 for x in pools.values())
                else sum(
                    x["aggregate_demand_GBs"] * _BYTES_PER_US_PER_GBS * x["local_scale"]
                    for x in pools.values()
                )
            )
            global_scale = min(1.0, capacity / capped_demand) if capped_demand else 1.0
            scales = {k: x["local_scale"] * global_scale for k, x in pools.items()}
            for key, x in pools.items():
                rate_GBs = x["group_demand_GBs"] * scales[key]
                x.update(
                    service_scale=scales[key],
                    group_GBs=rate_GBs,
                    aggregate_GBs=rate_GBs,
                )
            if completed == len(events):
                break
            end = min(next_times)
            dt = end - now
            # Compare service durations in microseconds before adding them to the
            # clock. Subtracting large timestamps can lose the final service step.
            service_steps = []
            for job in active.values():
                part = job.services[0]
                scale = scales.get(self._pool_of(job), 1.0)
                time_to_finish = part.remaining_us / scale
                service_steps.append((part, scale, time_to_finish))
                if time_to_finish < dt:
                    dt = time_to_finish
                    end = now + dt
            if not math.isfinite(end):
                if blocked:
                    self._resolve_cache_start(events[blocked[0]], now)
                    raise ValueError("COPY capacity scheduling cannot make progress")
                raise ValueError("Event graph dependency graph contains a cycle")
            rates = {
                d: sum(
                    x["aggregate_GBs"] * _BYTES_PER_US_PER_GBS
                    for x in pools.values()
                    if x["direction"] == d.value
                )
                for d in _Direction
            }
            if dt > 0:
                self.hbm_summary["peak_total_GBs"] = max(
                    self.hbm_summary["peak_total_GBs"], sum(rates.values()) / _BYTES_PER_US_PER_GBS
                )
                for key, x in pools.items():
                    label = labels[key]
                    self.hbm_summary["peak_group_pool_GBs"][label] = max(
                        self.hbm_summary["peak_group_pool_GBs"][label], x["group_GBs"]
                    )
                    self.hbm_summary["group_pool_cap_active_us"][label] += (
                        dt if x["local_scale"] < 1 else 0.0
                    )
                self.hbm_summary["concurrent_us"] += dt if directions == 2 else 0.0
                for d in rates:
                    self.hbm_summary[f"served_{d.value}_bytes"] += rates[d] * dt
                if self.retain_trace and directions:
                    self.hbm_summary["intervals"].append(
                        dict(
                            start_us=now,
                            end_us=end,
                            read_GBs=rates[_Direction.READ] / _BYTES_PER_US_PER_GBS,
                            write_GBs=rates[_Direction.WRITE] / _BYTES_PER_US_PER_GBS,
                            read_demand_GBs=demand[_Direction.READ] / _BYTES_PER_US_PER_GBS,
                            write_demand_GBs=demand[_Direction.WRITE] / _BYTES_PER_US_PER_GBS,
                            total_capacity_GBs=capacity / _BYTES_PER_US_PER_GBS,
                            global_limit_scale=global_scale,
                            pools={labels[key]: pool for key, pool in pools.items()},
                        )
                    )
            for part, scale, time_to_finish in service_steps:
                if dt == time_to_finish:
                    part.remaining_us = 0.0
                else:
                    part.remaining_us = max(0.0, part.remaining_us - dt * scale)
            now = end
        self._trace_records.sort(key=lambda row: (row["start"], row["event_id"]))
        self.online_profile.update(
            graph_schedule_s=time.perf_counter() - started,
            graph_event_count=completed,
            graph_dependency_count=sum(
                len({p.event_id for p in e.predecessors}) for e in events.values()
            ),
        )
        events.clear()
