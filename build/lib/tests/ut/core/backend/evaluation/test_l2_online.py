"""Online cache timing, structural dependency boundaries and prepared pricing."""
from types import SimpleNamespace
import random

import pytest

from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.l2_evaluation import OnlineSDCMDurationProvider
from core.backend.evaluation.l2_scheduler import SDCMEventEvaluator
from core.backend.evaluation.l2_sdcm import OnlineSDCM, AccessGroup, CacheAccess
from core.common.entity import CoreUnit, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.event_view import Event, ResourceId, PredecessorKind
from tests.ut.core.backend.evaluation.test_l2_sdcm import backend, copy_event, load_reference, run_dsl


def test_incremental_history_matches_independent_reference_in_shuffled_order():
    rng = random.Random(214)
    groups = [AccessGroup(i, rng.choice(['read', 'write']),
                          tuple(CacheAccess(k, 32*(k+1)) for k in rng.sample(range(8), 3)))
              for i in range(80)]
    model = OnlineSDCM(groups, 1024, 4)
    rng.shuffle(groups)
    reference = load_reference()
    tiles = [SimpleNamespace(cache_accesses=[reference.CacheTileAccess(a.key, a.size) for a in g.accesses],
                             input_bias=0 if g.kind == 'read' else -1, cache_stat_weight=1) for g in groups]
    reference.calculate_l2_hit_probability(tiles, 1024, 4)
    for group, tile in zip(groups, tiles):
        assert model.visit(group).probability == pytest.approx(tile.l2_hit_prob, abs=1e-12, rel=0)
    with pytest.raises(ValueError, match='visited once'):
        model.visit(groups[0])


def manual_scheduler(provider=None):
    scheduler = SDCMEventEvaluator(duration_provider=provider or OnlineSDCMDurationProvider(backend()),
                                   subtask_profile_cache=False)
    scheduler._reset_runtime_state()
    return scheduler


def prepare(scheduler, event):
    scheduler._add_predecessors(event)
    scheduler._schedule_event(event)
    scheduler._record_event(event)


class TimedProvider(OnlineSDCMDurationProvider):
    """Use fixed delays for local test events, real cache pricing for copies."""
    def prepare(self, event):
        if 'test_delay' in event.attrs:
            self.prepared[event.id] = DurationResult(event.attrs['test_delay'])
        else:
            super().prepare(event)


def test_future_event_cannot_warm_an_earlier_other_core_access():
    s = manual_scheduler(TimedProvider(backend()))
    delay = Event(0, TileOpCode.MUL, ResourceId(CoreUnit.VEC, 0, 0), attrs={'test_delay': 10})
    later = copy_event(1)
    later.add_predecessor(0, PredecessorKind.SYNC, 'delayed read')
    earlier = copy_event(2)
    earlier.resource = ResourceId(CoreUnit.AIV_MTE2, 1, 0)
    # Construction order differs from actual start order. Local buffers are
    # private to each subtask, so avoid inventing cross-core WAW dependencies.
    for e in [delay, later, earlier]:
        s._dep_readers = {}; s._dep_writers = {}
        prepare(s, e)
    s._finish_event_preparation()
    assert [e['event_id'] for e in s._trace_records] == [0, 2, 1]
    assert earlier.attrs['_l2_accesses'][0]['hit_probability'] == 0
    assert later.attrs['_l2_accesses'][0]['hit_probability'] == 1
    assert s._timings[1].start == 10


def test_hit_shortens_dependency_and_changes_order_before_cache_pollution(monkeypatch):
    class ControlledReadTiming(TimedProvider):
        def estimate(self, event):
            if event.op_code == TileOpCode.COPY:
                hit = event.attrs['_l2_probabilities'][0]
                return DurationResult(1 if hit == 1 else 10)
            return super().estimate(event)

    from core.arch.config import L2SDCMConfig
    b = backend()
    monkeypatch.setattr(b.hardware.config, 'l2_model_sdcm', L2SDCMConfig(0.125, 1))  # 128 bytes
    s = manual_scheduler(ControlledReadTiming(b))
    # A is warmed at t=0. Another core reads A at t=0, completes at t=1,
    # and its dependent read must see A before a third core pollutes at t=5.
    warm, fast, dependent, polluter = [copy_event(i) for i in [0,1,2,4]]
    dependent.add_predecessor(1, PredecessorKind.SYNC, 'read after hit')
    delay = Event(3, TileOpCode.MUL, ResourceId(CoreUnit.VEC, 3, 0), attrs={'test_delay':5})
    polluter.reads[0] = type(polluter.reads[0])('B',(0,),(64,),MemLoc.GM,polluter.reads[0].dtype)
    polluter.add_predecessor(3, PredecessorKind.SYNC, 'pollution at t=5')
    for e in [warm,fast,dependent,delay,polluter]:
        if e.op_code==TileOpCode.COPY:
            e.resource=ResourceId(CoreUnit.AIV_MTE2,e.id,0)
        s._dep_readers={}; s._dep_writers={}
        prepare(s,e)
    s._finish_event_preparation()
    assert s._timings[2].start==1
    assert dependent.attrs['_l2_probabilities']==(1,)
    assert s._timings[4].start==5
    assert s.duration_provider.history.position==4  # candidates never update history


def test_barrier_waits_for_all_resource_frontiers_without_duration_guess():
    s = manual_scheduler(TimedProvider(backend()))
    a = Event(0, TileOpCode.MUL, ResourceId(CoreUnit.VEC, 0, 0), subtask_id='task', attrs={'test_delay': 10})
    b = Event(1, TileOpCode.MUL, ResourceId(CoreUnit.AIV_MTE3, 0, 0), subtask_id='task', attrs={'test_delay': 1})
    barrier = Event(2, TileOpCode.BARRIER, subtask_id='task')
    for e in [a, b, barrier]:
        prepare(s, e)
    assert {p.event_id for p in barrier.predecessors} == {0, 1}
    s._finish_event_preparation()
    assert s._timings[2].start == 10


def test_push_frontier_excludes_events_after_push():
    s = manual_scheduler(TimedProvider(backend()))
    task = SimpleNamespace(id='producer')
    for i, delay in enumerate([10, 1]):
        prepare(s, Event(i, TileOpCode.MUL, ResourceId(CoreUnit.VEC, i, 0),
                         subtask_id=task.id, attrs={'test_delay': delay}))
    s._eval_region_dim = lambda value, *args: value
    s._record_channel_ready_marker(SimpleNamespace(attrs={'channel':'pipe','token':0}), task)
    prepare(s, Event(2, TileOpCode.MUL, ResourceId(CoreUnit.VEC, 2, 0),
                     subtask_id=task.id, attrs={'test_delay': 100}))
    s._edges_by_dst={'consumer':{'producer':[SimpleNamespace(channel='pipe',token=0)]}}
    s._subtask_dependencies={'consumer':{'producer'}}
    consumer=Event(3, TileOpCode.BARRIER, subtask_id='consumer')
    s._add_subtask_dependency_predecessors(consumer,SimpleNamespace(id='consumer'))
    assert {p.event_id for p in consumer.predecessors} == {0,1}
    prepare(s, consumer)
    s._finish_event_preparation()
    assert s._timings[3].start == 10


def test_all_independent_consumer_roots_observe_channel_boundary():
    s=manual_scheduler(TimedProvider(backend()))
    prepare(s,Event(0,TileOpCode.MUL,ResourceId(CoreUnit.VEC,0,0),
                    subtask_id='producer',attrs={'test_delay':10}))
    s._subtask_dependencies={'consumer':{'producer'}}
    s._preparing_subtask=SimpleNamespace(id='consumer')
    for i in [1,2]:
        prepare(s,Event(i,TileOpCode.MUL,ResourceId(CoreUnit.VEC,i,0),
                        subtask_id='consumer',attrs={'test_delay':1}))
    s._finish_event_preparation()
    assert s._timings[1].start==s._timings[2].start==10


def test_war_retains_readers_on_different_resources():
    s = manual_scheduler(TimedProvider(backend()))
    region = copy_event().writes[0]
    for i, delay in enumerate([10, 1]):
        prepare(s, Event(i,TileOpCode.MUL,ResourceId(CoreUnit.VEC,i,0),reads=[region],
                         subtask_id='task',attrs={'test_delay':delay}))
    write=Event(2,TileOpCode.MUL,ResourceId(CoreUnit.AIV_MTE3,0,0),writes=[region],
                subtask_id='task',attrs={'test_delay':1})
    prepare(s,write)
    assert {p.event_id for p in write.predecessors} == {0,1}
    s._finish_event_preparation()
    assert s._timings[2].start == 10


def test_real_trace_is_chronological_and_off_path_unchanged():
    online=run_dsl(); off=run_dsl(enabled=False)
    assert [e['start'] for e in online.trace] == sorted(e['start'] for e in online.trace)
    assert online.tuning_result['l2_cache']['order_model']=='online_start_v1'
    assert online.tuning_result['l2_cache']['passes']==1
    assert off.l2_statistics is None
    assert off.data_transfer==online.data_transfer


@pytest.mark.parametrize('suite',['plain','ascend_c_api'])
@pytest.mark.parametrize('probability',[0,0.3,1])
def test_prepared_timing_matches_normal_costmodel_without_second_lowering(suite, probability):
    from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
    provider=OnlineSDCMDurationProvider(backend(suite))
    event=copy_event()
    if suite=='ascend_c_api':
        event.op_code=TileOpCode.DATA_COPY
    provider.prepare(event)
    event.attrs['_l2_probabilities']=(probability,)
    expected=MirCostModelDurationProvider(backend(suite),collect_l2_transfers=True).estimate(event)
    provider.inner._predict_with_selection=lambda *args: pytest.fail('API lowered twice')
    actual=provider.estimate(event)
    assert actual.latency==pytest.approx(expected.latency)
    assert actual.cycles==pytest.approx(expected.cycles)
    assert actual.unit_latency==pytest.approx(expected.unit_latency)
    assert actual.data_transfer==expected.data_transfer


@pytest.mark.parametrize('probabilities',[(0,1),(1,0),(0.3,0.8)])
def test_prepared_compound_api_keeps_distinct_transfer_probabilities(probabilities):
    from tests.ut.core.backend.evaluation.test_l2_sdcm import api_event
    from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
    p=OnlineSDCMDurationProvider(backend('ascend_c_api'))
    event=api_event(attrs={'overload':'nd2nz','nd_num':1,'n_value':2,'d_value':32,
                          'src_d_value':48,'dst_nz_n_stride':1,'dst_nz_c0_stride':16})
    p.prepare(event)
    assert len(p.transfers[event.id])==2
    event.attrs['_l2_probabilities']=probabilities
    expected=MirCostModelDurationProvider(backend('ascend_c_api'),collect_l2_transfers=True).estimate(event)
    p.inner._predict_with_selection=lambda *args: pytest.fail('API lowered twice')
    actual=p.estimate(event)
    assert actual.latency==pytest.approx(expected.latency)
    assert actual.unit_latency==pytest.approx(expected.unit_latency)
    assert actual.data_transfer==expected.data_transfer
