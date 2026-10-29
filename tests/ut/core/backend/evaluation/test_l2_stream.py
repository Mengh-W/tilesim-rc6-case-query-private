import math
import random
from copy import copy
from types import SimpleNamespace as NS
import pytest

from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, OnlineSDCM, StreamingSDCM
from core.backend.evaluation.l2_access import L2Transfer, canonical_groups
from core.backend.evaluation.hivm_shared_state import iter_memory_ops
from core.backend.evaluation.evaluator import EventEvaluator
from core.common.backend_config import L2CachePolicy
from tests.ut.core.backend.evaluation import test_hivm_shared_state as shared


@pytest.mark.parametrize('seed', range(8))
def test_streaming_matches_batch_with_atomic_overlaps_and_writes(seed):
    rng=random.Random(seed)
    transfers=[]
    for i in range(500):
        start=rng.randrange(24)*16
        width=rng.randrange(1,9)*16
        transfers.append(L2Transfer((i,0),'write' if i%4==0 else 'read',('a',),((start,start+width),(1024+start,1024+start+width)),()))
    groups=canonical_groups(transfers,512)
    batch=OnlineSDCM(groups,512,4)
    stream=StreamingSDCM(512,4,batch.result.unit_bytes)
    for group in groups:
        expected=batch.visit(group)
        result=stream.visit(group)
        assert result.bytes==expected.bytes
        assert result.probability==pytest.approx(expected.probability,abs=1e-12)
    assert stream.result.statistics.to_dict()==batch.result.statistics.to_dict()
    assert not stream.result.accesses


def test_repeated_geometry_does_not_retain_visit_history():
    stream=StreamingSDCM(1024,4,16)
    for i in range(10000):
        value=stream.visit(AccessGroup(i,'read',(CacheAccess('a',16),CacheAccess('b',32))))
    assert value.probability==1
    assert len(stream.latest)==2
    assert stream.tree.left is stream.tree.right is None
    assert stream.tree.weight==3


@pytest.mark.parametrize('reverse',[False,True])
def test_shadow_uses_identical_shared_values_and_never_constructs_events(reverse):
    original,result=shared.run(shared.text(),groups=2,reverse=reverse)
    shadow=copy(original)
    EventEvaluator._reset_runtime_state(shadow)
    from core.backend.evaluation.l2_stream import _install_numeric_namespace
    _install_numeric_namespace(shadow)
    shadow._event_from_op=lambda *args: pytest.fail('shadow constructed an Event')
    operations=list(iter_memory_ops(shadow,original._graph,original.execution_plan))
    assert len(operations)==len(result.events)
    assert shadow._fast_mode_metadata['hivm_shared_state']==original._fast_mode_metadata['hivm_shared_state']
    assert shadow._next_event_id==0


@pytest.mark.parametrize('field,value',[('shared_max_steps',0),('shared_max_spool_bytes',-1),('shared_max_seconds',math.inf),('shared_max_intervals',True)])
def test_resource_budget_validation(field,value):
    with pytest.raises(ValueError):L2CachePolicy(**{field:value})


@pytest.mark.parametrize('reverse',[False,True])
def test_sliced_scalar_dependencies_preserve_shared_values(reverse):
    from dataclasses import replace
    from core.backend.evaluation.l2_shared import memory_slice
    from core.backend.evaluation.l2_stream import _slice_live_scalars
    original,_=shared.run(shared.text(),reverse=reverse)
    shadow=copy(original)
    EventEvaluator._reset_runtime_state(shadow)
    from core.backend.evaluation.l2_stream import _install_numeric_namespace
    _install_numeric_namespace(shadow)
    tasks=[replace(t,body=_slice_live_scalars(memory_slice(t.body))) for t in original._graph.subtasks]
    graph=NS(subtasks=tasks,channels=[],dependencies={})
    list(iter_memory_ops(shadow,graph,original.execution_plan))
    assert shadow._fast_mode_metadata['hivm_shared_state']==original._fast_mode_metadata['hivm_shared_state']


def test_stream_spool_binding_tail_and_transactional_budget(monkeypatch):
    from dataclasses import dataclass, field, replace
    from core.frontend.ir.mir.core import MirOp, ForOp, IndexVar
    from core.frontend.ir.mir.effects import Effect, TensorRegion
    from core.common.entity import MemLoc, DType
    from core.backend.evaluation.l2_stream import prepare_streaming
    import core.backend.evaluation.l2_stream as stream

    @dataclass
    class Task:
        id: str = 'a'
        core_type: str = 'AIV'
        index_env: dict = field(default_factory=lambda:{'hivm_block_idx':0})
        task_attrs: dict = field(default_factory=lambda:{'hivm_dynamic_block_idx':True,'launch_aiv_core_count':3})
        pushes: tuple = ()
        pops: tuple = ()
        body: list = field(default_factory=list)

    # Other cores first touch the address that core0 reads in its second round.
    op=MirOp('ts.copy',effects=[Effect.read(TensorRegion('gm',(0,),(16,),MemLoc.GM,DType.FP16))])
    task=Task(body=[ForOp(IndexVar('i'),0,'2 if hivm_block_idx == 0 else 1',body=[op])])
    ev=EventEvaluator()
    ev._reset_runtime_state()
    ev._graph=NS(subtasks=[task],channels=[],dependencies={})
    ev.execution_plan=NS(ordering=NS(subtask_order=['a']))
    ev._pending_events={100:NS(subtask_id='a'),101:NS(subtask_id='a')}
    ev._event_from_op=lambda op,task,env:NS(block=task.index_env['hivm_block_idx'],iteration=env['i'])
    def transfer(key,offset):
        return L2Transfer(key,'read',('a',),((offset,offset+16),),())
    class Collector:
        def __init__(self,backend):pass
        def describe(self,event):
            return [transfer((0,0),16 if event.block or event.iteration else 0)]
    monkeypatch.setattr(stream,'SDCMDurationProvider',Collector)
    def provider(policy):
        return NS(backend=NS(eval_config=NS(l2_cache=policy)),shared_metadata={},shared_results=None,
            transfers={100:[transfer((100,0),0)],101:[transfer((101,0),16)]},
            arc_config=NS(l2_model_sdcm=NS(effective_capacity_bytes=lambda:1024,associativity=4)))
    p=provider(L2CachePolicy('sdcm','auto'))
    prepare_streaming(p,ev)
    assert p.shared_metadata['shared_status']=='estimated'
    assert p.shared_metadata['shadow_transfers']==4
    assert p.canonical_access_count==4
    assert p.shared_results[(100,0)].probability==0
    assert p.shared_results[(101,0)].probability==1
    assert ev._next_event_id==0
    failed=provider(L2CachePolicy('sdcm','auto',shared_max_spool_bytes=16))
    sentinel=object()
    failed.history=sentinel
    prepare_streaming(failed,ev)
    assert failed.shared_metadata['shared_status']=='unsupported'
    assert failed.shared_results is None and failed.history is sentinel
    assert len(failed.transfers)==2


@pytest.mark.parametrize('seed',range(5))
def test_rectangular_partition_preserves_holes_partial_overlap_and_gcd(seed):
    from dataclasses import replace
    from functools import reduce
    from core.backend.evaluation.l2_geometry import compact_spans, rectangular_groups
    rng=random.Random(seed)
    transfers=[]
    for i in range(100):
        row,col=rng.randrange(6),rng.randrange(4)*16
        n,width=rng.randrange(1,6),rng.randrange(1,5)*16
        spans=tuple((r*256+col,r*256+col+width) for r in range(row,row+n))
        transfers.append(L2Transfer(i,'read' if i%3 else 'write',('a',),spans,()))
    exact=canonical_groups(transfers,1024)
    groups,partition_unit=rectangular_groups([replace(t,spans=compact_spans(t.spans)) for t in transfers],1024)
    batch=OnlineSDCM(exact,1024,4)
    unit=reduce(math.gcd,(b-a for t in transfers for a,b in t.spans),partition_unit)
    assert unit==batch.result.unit_bytes
    stream=StreamingSDCM(1024,4,unit)
    for a,b in zip(exact,groups):
        x,y=batch.visit(a),stream.visit(b)
        assert x.bytes==y.bytes
        assert x.probability==pytest.approx(y.probability,abs=1e-12)


def test_shadow_namespace_preserves_string_resolution_and_reserved_helpers():
    from core.backend.evaluation.l2_stream import _install_numeric_namespace
    evaluator=EventEvaluator()
    evaluator._reset_runtime_state()
    original=evaluator._eval_namespace
    _install_numeric_namespace(evaluator)
    for env in ({'a':3,'b':4,'max':123},{'a':3,'b':'a+2'}):
        for expr in ('a+b','max(a,b)','ceildiv(b,a)'):
            assert eval(expr,{'__builtins__':{}},evaluator._eval_namespace(env))==eval(expr,{'__builtins__':{}},original(env))


def test_shadow_namespace_resolves_global_strings_against_dynamic_bindings():
    from core.backend.planning.symbols import SymbolEnv
    from core.backend.evaluation.l2_stream import _install_numeric_namespace
    evaluator=EventEvaluator(symbols=SymbolEnv({'a':2,'x':'a+2','dtype':'fp16'}))
    evaluator._reset_runtime_state()
    original=evaluator._eval_namespace
    _install_numeric_namespace(evaluator)
    for env in ({'other':3},{'a':7},{'fp16':16}):
        for key in ('a','x','dtype'):
            assert evaluator._eval_namespace(env)[key]==original(env)[key]
