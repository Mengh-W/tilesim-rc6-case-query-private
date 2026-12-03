"""Cross-frontend sync, capability fallback and indexed dependency regressions."""
from dataclasses import replace
from types import SimpleNamespace as NS
import random
import pytest
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.access_index import AccessIndex
from core.backend.evaluation.hivm_shared_state import _CrossTaskMemoryAudit
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event, PredecessorKind, ResourceId
from core.common.entity import DType, MemLoc, CoreUnit
from core.common.tile_op_enum import TileOpCode
from .test_hivm_pipe_sync import run,copy,sync,operations,MirOp


def region(i, size=16):
    return TensorRegion('out',(i,),(size,),MemLoc.GM,DType.FP16)


def test_directional_sync_does_not_require_source_dialect():
    body=[copy('store',MemLoc.UB,MemLoc.GM),
          sync('set_flag',src_unit=CoreUnit.AIV_MTE3,dst_unit=CoreUnit.VEC,flag_id='0'),
          sync('wait_flag',src_unit=CoreUnit.AIV_MTE3,dst_unit=CoreUnit.VEC,flag_id='0'),MirOp('ts.vf')]
    for op in body:op.attrs.pop('sync_type',None)
    result=run(body);store,vec=operations(result)
    assert result.timings[store.id].end==result.timings[vec.id].start==10


def test_interval_candidates_cover_brute_force_random_overlaps():
    rng=random.Random(19);index=AccessIndex();ev=EventEvaluator()
    for i in range(400):
        index[i]=NS(region=region(rng.randrange(-100,1000),rng.randrange(1,100)))
    # Exercise replacement and deletion as well as monotonic inserts.
    for i in range(0,400,3):del index[i]
    for i in range(1,400,3):index[i]=NS(region=region(i*16))
    for _ in range(100):
        r=region(rng.randrange(-100,1500),rng.randrange(1,200))
        expected={k for k,v in index.items() if ev._may_overlap_same_storage(r,v.region)}
        actual={k for k,v in index.candidates(r) if ev._may_overlap_same_storage(r,v.region)}
        assert actual==expected
    unknown=replace(region(0),offsets=('dynamic',))
    assert len(list(index.candidates(unknown)))==len(index)


def test_disjoint_writes_do_not_scan_history():
    ev=EventEvaluator();ev._reset_runtime_state();calls=0
    original=ev._may_overlap_same_storage
    def overlap(a,b):
        nonlocal calls
        calls+=1
        return original(a,b)
    ev._may_overlap_same_storage=overlap
    for i in range(2000):
        r=region(i*16)
        event=Event(i,TileOpCode.COPY,None,writes=[r])
        ev._add_predecessors(event);ev._register_write(r,i)
    assert calls==0
    event=Event(2001,TileOpCode.COPY,None,writes=[region(16*500+8)])
    ev._add_predecessors(event)
    assert {p.event_id for p in event.predecessors}=={500,501}


def audit_event(i,task,r,previous=None,kind=PredecessorKind.SYNC,write=True):
    event=Event(i,TileOpCode.COPY,ResourceId(CoreUnit.AIV_MTE3,0,0),subtask_id=task,
                reads=[] if write else [r],writes=[r] if write else [])
    if previous is not None:event.add_predecessor(previous,kind,'test')
    return event


def test_mix_audit_compacts_ordered_same_region_and_keeps_missing_sync_detection():
    ev=EventEvaluator();audit=_CrossTaskMemoryAudit(ev)
    for i in range(2000):
        audit.check(audit_event(i,str(i%2),region(0),i-1 if i else None))
        audit.prune({i})
    assert len(audit.accesses['out'])==1
    assert max(map(len,audit.clocks.values()))<=2
    assert audit.next_slot <= 2
    with pytest.raises(RuntimeError,match='CrossTaskMemoryDependencyError'):
        audit.check(audit_event(2001,'other',region(0)))


def test_mix_issue_edge_does_not_establish_completion():
    audit=_CrossTaskMemoryAudit(EventEvaluator())
    audit.check(audit_event(0,'a',region(0)))
    with pytest.raises(RuntimeError,match='CrossTaskMemoryDependencyError'):
        audit.check(audit_event(1,'b',region(0),0,PredecessorKind.ISSUE))


def test_mix_partial_overwrite_does_not_erase_unsynchronized_tail():
    audit=_CrossTaskMemoryAudit(EventEvaluator())
    audit.check(audit_event(0,'a',region(0,32)))
    audit.check(audit_event(1,'b',region(0,16),0))
    with pytest.raises(RuntimeError,match='CrossTaskMemoryDependencyError'):
        audit.check(audit_event(2,'c',region(16,16)))


def test_mix_clock_reachability_matches_dag_oracle():
    # Disjoint regions avoid early audit errors, so arbitrary DAGs exercise
    # chain splitting, merging and independent same-task/resource events.
    rng=random.Random(23);audit=_CrossTaskMemoryAudit(EventEvaluator());ancestors={}
    for i in range(200):
        event=audit_event(i,str(i%3),region(i*16))
        parents=rng.sample(range(i),min(i,rng.randrange(4)))
        expected=set()
        for p in parents:
            event.add_predecessor(p,PredecessorKind.SYNC,'oracle')
            expected.add(p);expected.update(ancestors[p])
        ancestors[i]=expected
        audit.check(event)
        clock=audit.clocks[i]
        actual={p for p in range(i) if clock.get(audit.stamps[p][0],0)>=audit.stamps[p][1]}
        assert actual==expected


@pytest.mark.parametrize(('arch', 'has_copy_curve'), [
    ('910B4', True), ('910B4-1', False), ('950PR_9599', False),
])
def test_missing_sdcm_hardware_has_explicit_compatibility_result(arch, has_copy_curve):
    from core.arch import ArchName,BuiltinHardwareTarget
    from core.common.backend_config import BackendConfig,EvalConfig,resolve_backend
    from core.backend.evaluation.engine import evaluate
    from core.backend.evaluation.request import EvaluationRequest
    from core.backend.planning import DefaultExecutionPlanner
    from core.frontend.dsl.ast_to_mir import dsl_to_mir
    from .test_l2_sdcm import repeated_copy
    backend=resolve_backend(BackendConfig(target=BuiltinHardwareTarget(ArchName(arch))))
    module=dsl_to_mir(repeated_copy)
    plan=DefaultExecutionPlanner(cv_group_num=backend.cv_group_num,aiv_lanes_per_group=backend.aiv_lanes_per_group).build_func(module.funcs[0])
    request=EvaluationRequest(backend=backend,execution=plan)
    if has_copy_curve:
        result = evaluate(module, request)
        assert result.tuning_result['l2_cache']['status'] == 'unsupported'
        assert result.tuning_result['l2_cache']['effective_model'] == 'off'
        assert result.tuning_result['engineering_policy']['l2_cache']['model'] == 'sdcm'
    else:
        # Disabling SDCM still leaves the GM->UB transfer to the bandwidth model.
        with pytest.raises(KeyError, match='no performance model for copy path GM->UB'):
            evaluate(module, request)
    strict=replace(backend.eval_config,l2_cache=replace(backend.eval_config.l2_cache,on_unsupported='error'))
    with pytest.raises(ValueError,match='no l2_model_sdcm'):
        evaluate(module,replace(request,backend=replace(backend,eval_config=strict)))


@pytest.mark.parametrize('axis', [0, 1, 2])
def test_multidimensional_disjoint_tiles_have_no_candidates(axis):
    index = AccessIndex()
    for i in range(2000):
        offsets = [0, 0, 0]
        offsets[axis] = i * 16
        r = replace(region(0), offsets=tuple(offsets), sizes=(16, 16, 16))
        assert list(index.candidates(r)) == []
        index[i] = NS(region=r)
    assert len(index) == 2000


def test_multidimensional_candidates_match_brute_force_after_mutations():
    rng = random.Random(31)
    index = AccessIndex()
    ev = EventEvaluator()
    def box():
        return replace(region(0), offsets=tuple(rng.randrange(-30, 30) for _ in range(3)),
                       sizes=tuple(rng.randrange(1, 20) for _ in range(3)))
    for i in range(300):
        index[i] = NS(region=box())
    for i in range(0, 300, 3):
        del index[i]
    for i in range(1, 300, 3):
        index[i] = NS(region=box())
    for _ in range(100):
        r = box()
        expected = {k for k, v in index.items() if ev._may_overlap_same_storage(r, v.region)}
        actual = {k for k, v in index.candidates(r) if ev._may_overlap_same_storage(r, v.region)}
        assert actual == expected


def test_mix_audit_disjoint_last_axis_does_not_scan_history():
    ev = EventEvaluator()
    audit = _CrossTaskMemoryAudit(ev)
    calls = 0
    original = ev._may_overlap_same_storage
    def overlap(a, b):
        nonlocal calls
        calls += 1
        return original(a, b)
    ev._may_overlap_same_storage = overlap
    for i in range(2000):
        r = replace(region(0), offsets=(0, i * 16), sizes=(1, 16))
        audit.check(audit_event(i, str(i % 2), r, i - 1 if i else None))
    assert calls == 0
