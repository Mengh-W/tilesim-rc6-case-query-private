"""COPY scheduling with group-local caps and an aggregate HBM R/W constraint.

Keep native startup/service curves and pipeline FIFO order. Fixed-fraction store
hit/miss branches advance independently and join before the next transfer.
Rates are constant between issue/service/branch-completion boundaries. Each
explicitly mapped core contributes its own requests.
No packet, bank or memory-controller state is instantiated.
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
    L2_WRITE = "l2_write"


class _Channel(Enum):
    READ = "read"
    AIC_WRITE = "aic_write"
    AIV_WRITE = "aiv_write"
    AIC_L2_WRITE = "aic_l2_write"
    AIV_L2_WRITE = "aiv_l2_write"


@dataclass
class Service:
    direction: _Direction | None
    bytes: float  # HBM bytes moved by this event.
    native_us: float
    remaining_us: float  # Work at the native curve's service rate.
    parallel: tuple = ()  # Hit/miss branches of one store; join before the next transfer.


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

    def run_func(self, func):
        result = super().run_func(func)
        tuning = result.operator_result.tuning_result
        tuning["shared_hbm"] = self.hbm_summary
        overlap = tuning["copy_overlap"]
        overlap["shared_contention"] = (
            f"{self.hbm_summary['scope']}: aggregate HBM cap, per-group read and HBM/L2 write pools; "
            "configured category and lane quotas"
        )
        if self.hbm_summary["write_l2_hit_probability"] > 0:
            overlap["hit_handling"] = (
                "stores with a source-to-L2 curve use the L2 and HBM curves for their nonempty "
                "byte fractions. Other stores use the native service time for each fraction"
            )
        return result

    @staticmethod
    def _parts(stage):
        return stage.parallel or (stage,)

    def _set_active_core_counts(self, graph):
        super()._set_active_core_counts(graph)
        if any(t.task_attrs.get("hivm_shared_state") for t in graph.subtasks):
            raise ValueError(
                "full-core shared_hbm does not support HiVM shared-state launches"
            )

    def _pool_of(self, job, part):
        direction = part.direction
        if direction is None:
            return None
        resource = job.event.resource
        is_aiv = resource.unit.core_type == CoreType.AIV
        if direction == _Direction.READ:
            channel = _Channel.READ
        elif direction == _Direction.L2_WRITE:
            channel = _Channel.AIV_L2_WRITE if is_aiv else _Channel.AIC_L2_WRITE
        else:
            channel = _Channel.AIV_WRITE if is_aiv else _Channel.AIC_WRITE
        return resource.cv_group, channel

    def _pool_capacities(self, events, config):
        groups = {e.resource.cv_group for e in events.values() if e.resource is not None}
        if None in groups:
            raise ValueError("full-core shared_hbm requires an explicit cv_group")
        channels = {
            _Channel.READ: (_Direction.READ, config["group_read_capacity_GBs"]),
            _Channel.AIC_WRITE: (_Direction.WRITE, config["aic_write_capacity_GBs"]),
            _Channel.AIV_WRITE: (_Direction.WRITE, config["aiv_write_capacity_GBs"]),
        }
        if (config["write_l2_hit_probability"] > 0 or config["aic_l2_write_capacity_GBs"] is not None
                or config["aiv_l2_write_capacity_GBs"] is not None):
            channels[_Channel.AIC_L2_WRITE] = (_Direction.L2_WRITE, config["aic_l2_write_capacity_GBs"])
            channels[_Channel.AIV_L2_WRITE] = (_Direction.L2_WRITE, config["aiv_l2_write_capacity_GBs"])
        return {(group, channel): spec for group in sorted(groups) for channel, spec in channels.items()}

    def _read_share_scales(self, flows, config):
        """Quota applies only to concurrent HBM reads in the same mapped group.

        Cube gets one third, the active vector lanes share two thirds. An
        unused quota is released when its request finishes, not lent while
        that request still has bytes to serve. Native demand remains a ceiling.
        """
        scales, records = {}, []
        cap = config["group_read_capacity_GBs"]
        if config["group_read_allocation"] != "cube_vector_1_2" or cap is None:
            return scales, records
        groups = defaultdict(list)
        for job, part in flows:
            if part.direction == _Direction.READ and part.bytes > 0:
                groups[self._pool_of(job, part)].append((job, part))
        for pool, members in groups.items():
            cube = [
                (j, p)
                for j, p in members
                if j.event.resource.unit.core_type == CoreType.AIC
            ]
            vectors = [
                (j, p)
                for j, p in members
                if j.event.resource.unit.core_type == CoreType.AIV
            ]
            if not cube or not vectors:
                continue
            for job, part in members:
                is_cube = job.event.resource.unit.core_type == CoreType.AIC
                quota = cap / 3 / len(cube) if is_cube else cap * 2 / 3 / len(vectors)
                demand = part.bytes / part.native_us / _BYTES_PER_US_PER_GBS
                scale = min(1.0, quota / demand)
                scales[id(part)] = scale
                records.append(
                    dict(
                        pool=f"{pool[0]}:{pool[1].value}",
                        event_id=job.event.id,
                        core_type="AIC" if is_cube else "AIV",
                        lane=job.event.resource.lane,
                        quota_GBs=quota,
                        native_demand_GBs=demand,
                        quota_scale=scale,
                    )
                )
        return scales, records

    def _write_share_scales(self, flows, config):
        """Each active Vector lane gets an equal quota in its destination pool.

        HBM and L2 branches release quotas independently on completion.
        Native demand remains a ceiling, including for an undersubscribed lane.
        """
        scales, records = {}, []
        if config["aiv_write_allocation"] != "equal_active_lanes":
            return scales, records
        groups = defaultdict(list)
        for job, part in flows:
            if (
                job.event.resource.unit.core_type == CoreType.AIV
                and part.direction in {_Direction.WRITE, _Direction.L2_WRITE}
                and part.bytes > 0
            ):
                groups[self._pool_of(job, part)].append((job, part))
        for pool, members in groups.items():
            direction = members[0][1].direction
            cap = (
                config["aiv_write_capacity_GBs"]
                if direction == _Direction.WRITE
                else config["aiv_l2_write_capacity_GBs"]
            )
            if cap is None:
                continue
            quota = cap / len(members)
            for job, part in members:
                demand = part.bytes / part.native_us / _BYTES_PER_US_PER_GBS
                scale = min(1.0, quota / demand)
                scales[id(part)] = scale
                records.append(
                    dict(
                        pool=f"{pool[0]}:{pool[1].value}",
                        event_id=job.event.id,
                        lane=job.event.resource.lane,
                        quota_GBs=quota,
                        native_demand_GBs=demand,
                        quota_scale=scale,
                    )
                )
        return scales, records

    def _copy_job(self, event, now, write_hit):
        self._before_event_duration(event, now)
        result = self._duration(event)
        if any(
            MemLoc.GM in path and size > 0
            for path, size in result.data_transfer.items()
        ) and not result.costmodel.get("transfer_instructions"):
            raise ValueError(
                f"shared_hbm event {event.id} ({event.op_code.value}) requires physical descriptors for GM traffic"
            )
        service = result.latency
        performance = self.duration_provider.arc_config.performance
        parts = []
        read_bytes = write_bytes = l2_write_bytes = 0.0
        original_described = completion_delta = 0.0
        store_curves = []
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
            src, dst = request.src_mem, request.dst_mem
            h = request.l2_hit_probability
            if global_hit is not None and h is not None:
                # The bandwidth predictor applies the global hit rate itself.
                request = replace(request, l2_hit_probability=None)
            prediction = performance.predict_bandwidth_many(request, include_service=True)
            duration = prediction.service_us
            service -= max(0.0, prediction.latency - duration)
            original_described += duration
            direction, volume = None, 0.0
            if src == MemLoc.GM:
                if h is None:
                    h = global_hit
                direction, volume = _Direction.READ, size * (1 - (h or 0.0))
                read_bytes += volume
            elif dst == MemLoc.GM:
                direction, volume = _Direction.WRITE, size * (1 - write_hit)
                write_bytes += volume
                hit_volume = size * write_hit
                l2_write_bytes += hit_volume
                if hit_volume:
                    if duration <= 0:
                        raise ValueError(
                            "positive write traffic requires positive native service time"
                        )
                    # UB stores require an L2 curve. Other sources use it when configured.
                    if src == MemLoc.UB or performance.supports_bandwidth(src, MemLoc.L2):
                        # Query each path for its own fraction of the payload.
                        # Keep burst count/strides; round only the curve query up
                        # to a byte. Resource accounting retains exact fractions.
                        branches, completions = [], []
                        for name, fraction, target in (
                            (_Direction.L2_WRITE, write_hit, MemLoc.L2),
                            (_Direction.WRITE, 1 - write_hit, MemLoc.GM),
                        ):
                            if not fraction:
                                continue
                            split = replace(
                                request,
                                dst_mem=target,
                                burst_len=max(
                                    1, math.ceil(request.burst_len * fraction)
                                ),
                            )
                            branch_prediction = performance.predict_bandwidth_many(split, include_service=True)
                            native = branch_prediction.service_us
                            completion = branch_prediction.latency
                            branches.append(
                                Service(
                                    name, size * fraction, native, native
                                )
                            )
                            completions.append(completion)
                            store_curves.append(
                                dict(
                                    direction=name.value,
                                    bytes=size * fraction,
                                    curve_bytes=split.bytes_per_core,
                                    native_service_us=native,
                                    native_completion_us=completion,
                                )
                            )
                        duration = max(p.native_us for p in branches)
                        completion_delta += (
                            max(completions)
                            - prediction.latency
                        )
                    else:
                        # Without an L2 curve (e.g. 9579 FIXPIPE), use the native store time.
                        branches = [Service(_Direction.L2_WRITE, hit_volume, duration, duration)]
                        if volume:
                            branches.append(
                                Service(_Direction.WRITE, volume, duration, duration)
                            )
                    parts.append(
                        Service(None, 0.0, duration, duration, tuple(branches))
                    )
                    continue
            if duration <= 0 and volume:
                raise ValueError(
                    "positive HBM traffic requires positive native service time"
                )
            parts.append(
                Service(direction if volume else None, volume, duration, duration)
            )
        service = min(result.latency, max(service, original_described, 0.0))
        original_service = service
        scale = 1.0
        if original_described > service:
            # A compound API can overlap internal instruction costs. Retain its
            # native total, apportioning that total over ordered physical moves.
            scale = service / original_described
            for p in parts:
                for branch in (p,) + p.parallel:
                    branch.native_us *= scale
                    branch.remaining_us = branch.native_us
        elif service > original_described:
            residual = service - original_described
            parts.append(Service(None, 0.0, residual, residual))
        if store_curves:
            service = sum(p.native_us for p in parts)
            # Existing evaluator uses one startup phase per COPY. Preserve the
            # native parallel join: delay + max(branch service) = max(completion).
            latency = max(service, result.latency + completion_delta * scale)
            clock = result.cycles / result.latency if result.latency else 0.0
            result = replace(result, latency=latency, cycles=latency * clock)
        if any(b.bytes and b.native_us <= 0 for p in parts for b in self._parts(p)):
            raise ValueError("positive HBM traffic requires positive COPY service time")
        event.attrs["_shared_hbm"] = dict(
            replicas=1,
            read_bytes=read_bytes,
            write_bytes=write_bytes,
            l2_write_bytes=l2_write_bytes,
            write_l2_hit_probability=write_hit,
            native_service_us=service,
            write_policy=(
                "fixed_hit_miss_parallel_join"
                if write_hit
                else "explicit_GM_write_through"
            ),
            partial_hit_model="uniform_miss_bytes_over_native_service",
        )
        if store_curves:
            event.attrs["_shared_hbm"].update(
                write_cost_model="fractional_payload_hit_miss_curves_parallel_join",
                original_unsplit_service_us=original_service,
                store_curves=store_curves,
                startup_model="common_delay_preserving_native_parallel_completion",
            )
        self.hbm_summary["read_bytes"] += read_bytes
        self.hbm_summary["write_bytes"] += write_bytes
        self.hbm_summary["l2_write_bytes"] += l2_write_bytes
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
                "status_reason": "independent per-group HBM/L2 pools; parallel fixed-fraction store branches; proportional HBM demand",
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
            accounting="service including HBM/L2 contention; trace is request lifetime",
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
        config = self.duration_provider.arc_config.performance_models["bandwidth"]["shared_hbm"]
        pool_caps = self._pool_capacities(events, config)
        labels = {key: f"{key[0]}:{key[1].value}" for key in pool_caps}

        self.hbm_summary = dict(
            capacity_GBs=config["capacity_GBs"],
            allocation=config["allocation"],
            group_read_allocation=config["group_read_allocation"],
            aiv_write_allocation=config["aiv_write_allocation"],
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
            l2_write_bytes=0.0,
            served_l2_write_bytes=0.0,
            write_l2_hit_probability=config["write_l2_hit_probability"],
            write_split_model={0.0: "hbm_only", 1.0: "l2_only"}.get(
                config["write_l2_hit_probability"], "parallel_independent_branches_join"
            ),
            peak_total_GBs=0.0,
            concurrent_us=0.0,
        )
        if self.retain_trace:
            self.hbm_summary["intervals"] = []
        capacity = config["capacity_GBs"] * _BYTES_PER_US_PER_GBS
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
                while job.services and all(p.remaining_us <= 0 for p in self._parts(job.services[0])):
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
                    queues[event.resource].append(self._copy_job(event, now, config["write_l2_hit_probability"]))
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
                not job.services or all(p.remaining_us <= 0 for p in self._parts(job.services[0]))
                for job in active.values()
            ):
                continue
            flows = [
                (job, part)
                for job in active.values()
                for part in self._parts(job.services[0])
                if part.remaining_us > 0
            ]
            demand = {
                d: sum(p.bytes / p.native_us for _, p in flows if p.direction == d)
                for d in _Direction
            }
            simultaneous_read_write = demand[_Direction.READ] > 0 and demand[_Direction.WRITE] > 0
            share_scales, read_shares = self._read_share_scales(flows, config)
            write_scales, write_shares = self._write_share_scales(flows, config)
            share_scales.update(write_scales)
            # Each explicitly mapped job contributes its own demand once.
            pools = {}
            for key, (direction, limit) in pool_caps.items():
                pool_demand = sum(
                    p.bytes / p.native_us * share_scales.get(id(p), 1.0)
                    for job, p in flows if self._pool_of(job, p) == key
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
            hbm_pools = [x for x in pools.values() if x["direction"] != _Direction.L2_WRITE.value]
            capped_demand = (
                demand[_Direction.READ] + demand[_Direction.WRITE]
                if not share_scales and all(x["local_scale"] == 1 for x in hbm_pools)
                else sum(
                    x["aggregate_demand_GBs"] * _BYTES_PER_US_PER_GBS * x["local_scale"]
                    for x in hbm_pools
                )
            )
            global_scale = min(1.0, capacity / capped_demand) if capped_demand else 1.0
            scales = {
                key: pool["local_scale"] * (1.0 if pool["direction"] == _Direction.L2_WRITE.value else global_scale)
                for key, pool in pools.items()
            }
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
            for job, part in flows:
                scale = scales.get(self._pool_of(job, part), 1.0) * share_scales.get(id(part), 1.0)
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
                    self.hbm_summary["peak_total_GBs"],
                    (rates[_Direction.READ] + rates[_Direction.WRITE]) / _BYTES_PER_US_PER_GBS,
                )
                for key, x in pools.items():
                    label = labels[key]
                    self.hbm_summary["peak_group_pool_GBs"][label] = max(
                        self.hbm_summary["peak_group_pool_GBs"][label], x["group_GBs"]
                    )
                    self.hbm_summary["group_pool_cap_active_us"][label] += (
                        dt if x["local_scale"] < 1 else 0.0
                    )
                self.hbm_summary["concurrent_us"] += dt if simultaneous_read_write else 0.0
                for d in rates:
                    self.hbm_summary[f"served_{d.value}_bytes"] += rates[d] * dt
                if self.retain_trace and any(demand.values()):
                    self.hbm_summary["intervals"].append(
                        dict(
                            start_us=now,
                            end_us=end,
                            read_GBs=rates[_Direction.READ] / _BYTES_PER_US_PER_GBS,
                            write_GBs=rates[_Direction.WRITE] / _BYTES_PER_US_PER_GBS,
                            l2_write_GBs=rates[_Direction.L2_WRITE] / _BYTES_PER_US_PER_GBS,
                            read_demand_GBs=demand[_Direction.READ] / _BYTES_PER_US_PER_GBS,
                            write_demand_GBs=demand[_Direction.WRITE] / _BYTES_PER_US_PER_GBS,
                            total_capacity_GBs=capacity / _BYTES_PER_US_PER_GBS,
                            global_limit_scale=global_scale,
                            pools={labels[key]: pool for key, pool in pools.items()},
                            read_shares=read_shares,
                            write_shares=write_shares,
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
