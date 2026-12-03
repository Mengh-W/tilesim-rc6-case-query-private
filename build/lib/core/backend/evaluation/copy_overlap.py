"""Default COPY request/service approximation, with zero issue interval.

Keep every COPY and all RAW/WAR/WAW/sync dependencies. Only same-pipeline
ordering between supported COPYs changes to issue ordering. A FIFO service
calendar preserves completion order and limits throughput, so existing
dependency frontiers remain valid. No queue-depth or DRAM accuracy is claimed.
"""
from dataclasses import replace

from core.backend.evaluation.graph_scheduler import GraphEventEvaluator
from core.common.tile_op_enum import TileOpCode
from core.common.entity import MemLoc
from core.arch.performance import BandwidthRequest
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.backend.evaluation.cache_tracker import CacheMode
from core.frontend.ir.mir.event_view import EventTiming, PredecessorKind


class PreparedCopyDurationProvider:
    """Prepare ordinary costmodels without enabling or validating SDCM."""
    def __init__(self, backend):
        self.arc_config = backend.hardware.config
        self.inner = MirCostModelDurationProvider(backend, collect_l2_transfers=True)
        self.prepared = {}

    def prepare(self, event):
        self.prepared[event.id] = self.inner.estimate(event)

    def initialize_history(self):
        pass

    def on_start(self, event, start):
        pass

    def estimate(self, event):
        return self.prepared[event.id]


class CopyOverlapEvaluator(GraphEventEvaluator):
    supports_local_cache = True

    def run_func(self, func):
        result = super().run_func(func)
        result.operator_result.tuning_result["copy_overlap"] = {
            "experimental": True,
            "issue_interval_us": 0.0,
            "scope": "COPY and physical transfer APIs",
            "bandwidth_service": "gated curves: payload service term; other curves: clamped half/full-burst secant",
            "hit_handling": "GM reads use the L2 hit probability; stores use the native transfer path",
            "queue_capacity": "unbounded",
            "shared_contention": "static configured core-count curve",
            "component_time": "service intervals; trace start/end is request lifetime",
            "full_core_evaluation": True,
            "subtask_profile_replay": False,
        }
        return result

    def _ready_start(self, event, start):
        self._prepare_cache_effect(event)
        if self.cache_mode == CacheMode.ENFORCE and self._cache_tracker is not None:
            effect = event.attrs.get("_cache_effect")
            for cache_id, _key, size in effect.dst_reserve if effect else ():
                probe = start
                while size > 0 and not self._cache_tracker.can_reserve(cache_id, size, probe):
                    release = self._cache_tracker.next_release_time(cache_id, probe)
                    if release is None:
                        # A ready consumer may not yet have registered its
                        # future release. Let other ready events run first.
                        return None
                    probe = max(probe, release)
        return self._resolve_cache_start(event, start)

    def _reset_runtime_state(self):
        super()._reset_runtime_state()
        self._overlap_events = set()
        self._service_ready = {}

    def _add_sync_predecessors(self, event):
        super()._add_sync_predecessors(event)
        # HiVM already specifies source/destination pipelines (or manages a
        # cross-core channel). Its base implementation adds completion edges
        # for that scope; a whole-task frontier would serialize other pipes.
        if event.attrs.get("hivm_cross_sync_managed") or self._is_pipe_sync(event):
            return
        if event.op_code == TileOpCode.SET_FLAG:
            # Conservative completion fence until per-pipe flag scopes are
            # represented explicitly. Never signal an unfinished request.
            for predecessor in sorted(self._frontiers[event.subtask_id]):
                event.add_predecessor(predecessor, PredecessorKind.SYNC, "set flag completion frontier")
        if event.op_code == TileOpCode.WAIT_FLAG:
            flag = str(event.attrs.get("flag_id"))
            if flag in self._flag_events:
                event.add_predecessor(self._flag_events[flag], PredecessorKind.SYNC, "wait flag completion")

    def _finish_event_preparation(self):
        self._prepare_copy_order()
        super()._finish_event_preparation()

    def _prepare_copy_order(self):
        transfer_ops = {TileOpCode.COPY, TileOpCode.DATA_COPY, TileOpCode.DATA_COPY_PAD,
                        TileOpCode.FIXPIPE, TileOpCode.LOAD_DATA}
        for event in self._pending_events.values():
            if event.op_code in transfer_ops and event.resource is not None:
                self._overlap_events.add(event.id)
        for event in self._pending_events.values():
            if event.id not in self._overlap_events:
                continue
            event.predecessors = [
                replace(p, kind=PredecessorKind.ISSUE, reason="COPY issue order (zero interval)")
                if p.kind == PredecessorKind.RESOURCE and p.reason == "same resource"
                and p.event_id in self._overlap_events else p
                for p in event.predecessors]

    def _predecessor_ready(self, predecessor):
        t = self._timings[predecessor.event_id]
        return t.start if predecessor.kind == PredecessorKind.ISSUE else t.end

    def _schedule_event(self, event):
        if self._preparing_events or event.id not in self._overlap_events:
            return super()._schedule_event(event)
        issue = max((self._predecessor_ready(p) for p in event.predecessors), default=0.0)
        issue = max(issue, event.attrs.get("_schedule_not_before", 0.0))
        issue = self._resolve_cache_start(event, issue)
        self._before_event_duration(event, issue)
        result = self._duration(event)
        service = self._service_duration(event, result)
        delay = result.latency - service
        probabilities = event.attrs.get("_l2_probabilities", ())
        hit = probabilities[0] if probabilities else None
        service_start = max(issue + delay, self._service_ready.get(event.resource, 0.0),
                            self._resource_ready.get(event.resource, 0.0))
        end = service_start + service
        self._service_ready[event.resource] = end
        self._resource_ready[event.resource] = end
        self._apply_cache_effect(event, issue, end)
        clock = (result.cycles / result.latency) if result.latency else 0.0
        event.attrs.update(_data_transfer=result.data_transfer,
                           _small_pkt_transfer=result.small_pkt_transfer,
                           _unit_latency={event.resource.unit: service},
                           _cycles=service * clock, _costmodel={**result.costmodel,
                               "status": "approximation", "model_status": "experimental_copy_overlap",
                               "status_reason": "zero issue interval; uncalibrated service/delay split"})
        event.attrs["_copy_pipeline"] = dict(
            issue_us=issue, issue_interval_us=0.0, original_completion_us=result.latency,
            delay_us=delay, service_us=service, service_start_us=service_start,
            service_end_us=end, completion_us=end,
            queue_wait_us=service_start - issue - delay, hit_probability=hit,
            accounting="service time; request lifetime in trace start/end")
        self._timings[event.id] = EventTiming(event.id, issue, end, end - issue)

    @staticmethod
    def _transfer_requests(event, result):
        """Pair each physical payload with the request used by the bandwidth model."""
        probabilities = iter(event.attrs.get("_l2_probabilities", ()))
        local = {MemLoc.UB, MemLoc.L1, MemLoc.L0A, MemLoc.L0B, MemLoc.L0C}
        for inst in result.costmodel.get("transfer_instructions", ()):
            src, dst = MemLoc(inst["src_mem"]), MemLoc(inst["dst_mem"])
            h = next(probabilities, inst.get("l2_hit_probability")) if MemLoc.GM in {src, dst} else None
            if src != MemLoc.GM:
                h = None
            count = int(inst.get("blockCount", 1))
            size = int(inst.get("bytes", 0))
            if size <= 0 or count <= 0:
                continue
            yield size, BandwidthRequest(
                burst=count, burst_len=max(1, (size + count - 1) // count),
                src_mem=src, dst_mem=dst, core_type=event.resource.unit.core_type,
                core_count=1 if src in local and dst in local else int(inst.get("core_count", 1)),
                src_stride=int(inst.get("src_stride", 0)), dst_stride=int(inst.get("dst_stride", 0)),
                instruction=inst.get("bandwidth_instruction"), l2_hit_probability=h)

    def _service_duration(self, event, result):
        """Split each physical transfer, retaining all other instruction costs."""
        service = result.latency
        payload_total = 0.0
        performance = self.duration_provider.arc_config.performance
        for _, request in self._transfer_requests(event, result):
            prediction = performance.predict_bandwidth_many(request, include_service=True)
            payload_total += prediction.service_us
            service -= max(0.0, prediction.latency - prediction.service_us)
        # Preserve full timing for operations without a physical bandwidth
        # descriptor (e.g. vector fallback); never manufacture a startup term.
        return min(result.latency, max(service, payload_total, 0.0))

    def _record_event(self, event):
        if self._preparing_events or event.id not in self._overlap_events:
            return super()._record_event(event)
        timing = self._timings[event.id]
        p = event.attrs["_copy_pipeline"]
        # Do not sum overlapping request lifetimes as resource busy time.
        service_timing = EventTiming(event.id, p["service_start_us"], timing.end, p["service_us"])
        self._accumulate_result(event, service_timing)
        if self.retain_trace:
            row = self._trace_row(event, timing)
            if "_l2_accesses" in event.attrs:
                row["l2_cache"] = event.attrs["_l2_accesses"]
            self._trace_records.append(row)
        if self.retain_events:
            self._events.append(event)
