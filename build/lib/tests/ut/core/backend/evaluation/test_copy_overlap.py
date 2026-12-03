"""Request overlap must never bypass data hazards or completion waits."""
from dataclasses import replace
from types import SimpleNamespace
import pytest

from core.backend.evaluation.copy_overlap import CopyOverlapEvaluator
from core.backend.evaluation.duration_provider import DurationResult
from core.common.backend_config import EvalConfig
from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.event_view import Event, ResourceId, PredecessorKind
from tests.ut.core.backend.evaluation.test_l2_sdcm import copy_event


class Provider:
    def __init__(self):
        self.prepared = {}
        self.arc_config = SimpleNamespace(aiv_clock_freq=1000, performance=SimpleNamespace(
            predict_bandwidth_many=lambda request, *, include_service: SimpleNamespace(
                latency=request.bytes_per_core / 128, service_us=1.0)))
    def prepare(self, event):
        copy = event.op_code == TileOpCode.COPY
        self.prepared[event.id] = DurationResult(
            event.attrs.get('test_duration', 10 if copy else 0),
            costmodel={'transfer_instructions': [{'src_mem':'GM','dst_mem':'UB','bytes':128 * event.attrs.get('test_duration', 10),'core_count':1}]} if copy else {})
    def initialize_history(self): pass
    def on_start(self, event, start): pass
    def estimate(self, event): return self.prepared[event.id]


def run(events):
    s=CopyOverlapEvaluator(duration_provider=Provider(), retain_events=True)
    s._reset_runtime_state()
    for e in events:
        e.subtask_id='copy_test'
        s._add_predecessors(e); s._schedule_event(e); s._record_event(e)
    s._finish_event_preparation()
    return s


def copy(i, offset):
    e=copy_event(i,offset=offset)
    e.writes=[replace(e.writes[0],offsets=(offset,))]
    return e


def test_disjoint_requests_overlap_but_service_is_finite_and_barrier_waits():
    s=run([copy(0,0),copy(1,64),copy(2,128),Event(3,TileOpCode.BARRIER)])
    assert [s._timings[i].start for i in range(3)] == [0,0,0]
    assert [s._timings[i].end for i in range(3)] == [10,11,12]
    assert s._timings[3].start == 12
    assert sum(s._resource_busy.values()) == 3
    assert s._trace_records[1]['copy_pipeline']['service_start_us']==10


def test_wait_each_copy_retains_single_request_latency():
    s=run([copy(0,0),Event(1,TileOpCode.BARRIER),copy(2,64),Event(3,TileOpCode.BARRIER)])
    assert s._timings[3].end == 20


def test_waw_and_raw_wait_for_data_not_issue():
    a,b=copy(0,0),copy(1,0)
    use=Event(2,TileOpCode.ADD,ResourceId(CoreUnit.VEC,0,0),reads=b.writes,
              attrs={'test_duration':2})
    overwrite=copy(3,0)
    s=run([a,b,use,overwrite])
    assert s._timings[1].start==10
    assert s._timings[2].start==20
    assert s._timings[3].start==22
    assert any(p.kind==PredecessorKind.WAR for p in overwrite.predecessors)


def test_fifo_completion_keeps_frontier_valid_with_different_latencies():
    a,b=copy(0,0),copy(1,64);b.attrs['test_duration']=2
    s=run([a,b,Event(2,TileOpCode.BARRIER)])
    assert s._timings[1].end==11
    assert s._timings[2].start==11


def test_default_enabled_without_sdcm_and_can_be_disabled():
    assert EvalConfig().copy_overlap is True
    assert EvalConfig(copy_overlap=False).copy_overlap is False


def test_partial_destination_overlap_cannot_issue_early():
    a,b=copy(0,0),copy(1,32)
    s=run([a,b])
    assert s._timings[1].start==10


def test_set_wait_flag_is_a_completion_boundary():
    a,b=copy(0,0),copy(3,64)
    set_flag=Event(1,TileOpCode.SET_FLAG,attrs={'flag_id':7})
    wait_flag=Event(2,TileOpCode.WAIT_FLAG,attrs={'flag_id':7})
    s=run([a,set_flag,wait_flag,b])
    assert s._timings[2].start==10
    assert s._timings[3].start==10


@pytest.mark.parametrize("path", ["GM->UB", "GM->L1", "UB->GM", "L0C->UB", "L1->L0A", "L2->UB"])
def test_service_accepts_all_paths_and_core_counts(path):
    from core.arch.performance.bandwidth import ConfiguredBandwidthPredictor, BandwidthRequest
    from core.common.entity import MemLoc, CoreType
    p = ConfiguredBandwidthPredictor({'paths': {path: {
        'model': 'percore_latency_shared_ceiling_v1', 'peak_gbps_per_core': 20, 'latency_floor_ns': 0.05}}})
    src, dst = path.split('->')
    request = BandwidthRequest(2, 1000, MemLoc(src), MemLoc(dst), CoreType.AIV, 3)
    assert p.predict_many(request, include_service=True).service_us == pytest.approx(0.1)
    p.set_bandwidth_scale(0.5)
    assert p.predict_many(request, include_service=True).service_us == pytest.approx(0.2)


def test_table_interpolation_instruction_and_hit_split():
    from core.arch.performance.bandwidth import ConfiguredBandwidthPredictor, BandwidthRequest
    from core.common.entity import MemLoc, CoreType
    def curve(peak, floor):
        return {'model':'percore_latency_shared_ceiling_v1', 'per_core': {
            str(n): dict(local_peak_GBs=peak, latency_floor_ns=floor,
                         latency_rise_ns=0, latency_scale_bytes=100) for n in (2, 4)}}
    p = ConfiguredBandwidthPredictor({'paths': {
        'GM->UB': {'instructions': {'special': curve(20, 100)}},
        'L2->UB': {'instructions': {'special': curve(40, 10)}}}})
    r = BandwidthRequest(1, 2000, MemLoc.GM, MemLoc.UB, CoreType.AIV, 3,
                         instruction='special', l2_hit_probability=0.5)
    assert p.predict(r).latency == pytest.approx(0.13)
    assert p.predict_many(r, include_service=True).service_us == pytest.approx(0.075)


@pytest.mark.parametrize("opcode", [TileOpCode.COPY, TileOpCode.DATA_COPY,
                                   TileOpCode.DATA_COPY_PAD, TileOpCode.FIXPIPE, TileOpCode.LOAD_DATA])
def test_all_transfer_apis_preserve_completion_without_descriptors(opcode):
    a, b = copy(0, 0), copy(1, 64)
    a.op_code = b.op_code = opcode
    a.attrs['test_duration'] = b.attrs['test_duration'] = 10
    s = run([a, b, Event(2, TileOpCode.BARRIER)])
    assert s._timings[0].end == 10
    assert s._timings[2].start == (11 if opcode == TileOpCode.COPY else 20)


@pytest.mark.parametrize('sdcm', [False, True])
@pytest.mark.parametrize('cache_mode', ['off', 'record', 'enforce'])
def test_real_engine_cache_modes_and_explicit_disable(sdcm, cache_mode):
    from tests.ut.core.backend.evaluation.test_l2_sdcm import backend, repeated_copy
    from core.backend.evaluation.engine import evaluate
    from core.backend.evaluation.request import EvalOptions, EvaluationRequest
    from core.backend.planning import DefaultExecutionPlanner
    from core.frontend.dsl.ast_to_mir import dsl_to_mir
    b = backend(enabled=sdcm)
    module = dsl_to_mir(repeated_copy)
    plan = DefaultExecutionPlanner(cv_group_num=b.cv_group_num,
        aiv_lanes_per_group=b.aiv_lanes_per_group).build_func(module.funcs[0])
    options = EvalOptions(cache_mode=cache_mode)
    result = evaluate(module, EvaluationRequest(backend=b, execution=plan, options=options))
    assert result.latency > 0
    assert result.tuning_result['copy_overlap']['issue_interval_us'] == 0
    assert 'stores use the native transfer path' in result.tuning_result['copy_overlap']['hit_handling']
    assert any('copy_pipeline' in row for row in result.trace)
    if cache_mode != 'off':
        assert result._diagnostics['cache']['summary']['mode'] == cache_mode
    # Original SDCM mode does not support occupancy scheduling; compare its
    # off-cache baseline, preserving explicit overlap=False semantics.
    disabled = replace(b, eval_config=replace(b.eval_config, copy_overlap=False))
    baseline = evaluate(module, EvaluationRequest(backend=disabled, execution=plan))
    assert not any('copy_pipeline' in row for row in baseline.trace)
    assert baseline.data_transfer == result.data_transfer
    assert result.latency == pytest.approx(baseline.latency)  # all copies data-dependent


def test_capacity_wait_allows_ready_consumer_to_release_buffer():
    from core.backend.evaluation.cache_tracker import CacheMode
    from core.common.entity import MemLoc
    a, b = copy(0, 0), copy(2, 64)
    consume = Event(1, TileOpCode.COPY, ResourceId(CoreUnit.AIV_MTE3, 0, 0),
                    reads=a.writes, writes=[replace(a.reads[0], offsets=(128,))])
    evaluator = CopyOverlapEvaluator(duration_provider=Provider(), cache_mode=CacheMode.ENFORCE,
                                    cache_capacities={MemLoc.UB: 128})
    evaluator._reset_runtime_state()
    for e in (a, consume, b):
        e.subtask_id = 'capacity'
        evaluator._add_predecessors(e)
        evaluator._schedule_event(e)
        evaluator._record_event(e)
    evaluator._finish_event_preparation()
    assert evaluator._timings[2].start >= evaluator._timings[1].end
    assert evaluator._cache_tracker.overflow_count == 0


def test_hivm_flag_waits_for_source_completion_without_fencing_other_pipes():
    transfer = copy(0, 0)
    unrelated = Event(1, TileOpCode.ADD, ResourceId(CoreUnit.AIV_MTE3, 0, 0),
                      attrs={"test_duration": 100})
    attrs = dict(sync_type="hivm.hir.set_flag", src_unit=CoreUnit.AIV_MTE2,
                 dst_unit=CoreUnit.VEC, flag_id=0, cv_group=0, aiv_lane=0)
    signal = Event(2, TileOpCode.SET_FLAG, attrs=attrs)
    wait = Event(3, TileOpCode.WAIT_FLAG,
                 attrs={**attrs, "sync_type": "hivm.hir.wait_flag"})
    consumer = Event(4, TileOpCode.ADD, ResourceId(CoreUnit.VEC, 0, 0),
                     attrs={"test_duration": 2})
    result = run([transfer, unrelated, signal, wait, consumer])
    assert result._timings[1].end == 100
    assert result._timings[2].start == result._timings[0].end == 10
    assert result._timings[3].start == 10
    assert result._timings[4].start == 10
    assert any(p.event_id == transfer.id and p.kind == PredecessorKind.SYNC
               for p in signal.predecessors)
    assert not any(p.event_id == unrelated.id for p in signal.predecessors)
