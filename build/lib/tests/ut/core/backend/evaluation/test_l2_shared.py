"""Shared-cache approximations must preserve addresses and expose their limits."""
import pytest
from core.common.backend_config import L2CachePolicy
from core.backend.evaluation.l2_access import L2Transfer, canonical_groups
from core.backend.evaluation.l2_sdcm import AccessGroup, CacheAccess, OnlineSDCM
from core.backend.evaluation.l2_shared import compact_groups, estimate_groups


def transfer(i, spans, kind='read', storage=('A',)):
    return L2Transfer((i,0),kind,storage,tuple(spans),())


def run(ts, capacity, mode='replay'):
    gs=compact_groups(ts,capacity)
    return estimate_groups([gs],capacity,4,mode,16)


def test_no_reuse_is_cold_in_both_paths():
    ts=[transfer(0,[(0,16)]),transfer(1,[(16,32)])]
    a=run(ts,16,'auto');b=run(ts,16)
    assert a[2]=='analytic_cold_unique'
    assert a[1].to_dict()==b[1].to_dict()
    assert a[1].hit_rate==0


def test_guaranteed_residency_matches_replay():
    ts=[transfer(i,[(0,16)]) for i in range(5)]
    a=run(ts,1024,'auto');b=run(ts,1024)
    assert a[2]=='analytic_guaranteed_residency'
    assert a[1].to_dict()==b[1].to_dict()
    assert a[1].hit_rate==.8


def test_eviction_is_not_replaced_with_unique_ratio():
    ts=[transfer(i,[(16*x,16*x+16)]) for i,x in enumerate([0,1,2,3,4,0])]
    a=run(ts,32,'auto')
    assert a[2]=='memory_ordinal_replay'
    assert a[0][(5,0)].hit_bytes==0


def test_writes_pollute_cache():
    ts=[transfer(0,[(0,16)])]+[transfer(i,[(i*16,i*16+16)],'write',('C',)) for i in range(1,6)]+[transfer(6,[(0,16)])]
    a=run(ts,32)
    assert a[0][(6,0)].hit_bytes==0
    assert a[1].write_access_bytes==80


def test_distinct_allocations_do_not_alias():
    a=run([transfer(0,[(0,16)]),transfer(1,[(0,16)],storage=('B',))],1024,'auto')
    assert a[1].hit_rate==0


def test_partial_overlap_uses_interval_partition():
    ts=[transfer(0,[(0,32)]),transfer(1,[(16,48)])]
    a=run(ts,1024)
    assert a[0][(1,0)].probability==.5


def test_compaction_preserves_sdcm_byte_units():
    ts=[transfer(i,[(x*16,x*16+16),(1024+x*16,1040+x*16)]) for i,x in enumerate([0,1,2,3,0,1])]
    original=canonical_groups(ts,128)
    m=OnlineSDCM(original,128,4)
    for g in original:m.visit(g)
    result=run(ts,128)
    for key,value in result[0].items():
        assert value.hit_bytes==pytest.approx(m.result.accesses[key].hit_bytes)


def test_round_robin_shared_first_touch():
    s0=[AccessGroup((0,0),'read',(CacheAccess('a',16),))]
    s1=[AccessGroup((1,0),'read',(CacheAccess('a',16),))]
    values,stats,_,_=estimate_groups([s0,s1],1024,4)
    assert values[(0,0)].probability==0
    assert values[(1,0)].probability==1
    assert stats.hit_rate==.5


@pytest.mark.parametrize('args',[dict(model='off',shared_mode='auto'),dict(model='sdcm',shared_mode='bogus')])
def test_invalid_policy_rejected(args):
    with pytest.raises(ValueError):L2CachePolicy(**args)


def test_while_slice_preserves_before_after_boundary():
    from core.frontend.ir.mir.core import ForOp, IndexVar, MirOp
    from core.backend.evaluation.l2_shared import memory_slice
    from core.frontend.ir.mir.core import WhileOp
    from core.frontend.ir.mir.scalar import ScalarSnapshot, WhileControl
    meta=MirOp('ts.copy',scalar_effect=ScalarSnapshot('snapshot','x',0,1))
    node=WhileOp(IndexVar('i'),0,1,body=[MirOp('ts.gemm'),meta,MirOp('ts.add'),meta],control=WhileControl((),(),2,True,(),(),(),()))
    result=memory_slice([node])[0]
    assert result.body==[meta,meta]
    assert result.control.before_count==1
    assert node.control.before_count==2


def test_oversized_atomic_transfer_keeps_original_guard():
    from core.backend.evaluation.l2_access import UnsupportedL2Access
    with pytest.raises(UnsupportedL2Access):compact_groups([transfer(0,[(0,128)])],64)


def test_projected_budget_routes_to_streaming(monkeypatch):
    from types import SimpleNamespace as NS
    import core.backend.evaluation.l2_shared as shared
    import core.backend.evaluation.l2_stream as stream
    provider=object.__new__(shared.SharedL2DurationProvider)
    provider.backend=NS(eval_config=NS(l2_cache=L2CachePolicy('sdcm','auto')))
    provider.transfers={0:[transfer(0,[(0,16)])]*4}
    task=NS(task_attrs={'hivm_dynamic_block_idx':True,'launch_aic_core_count':28},core_type='AIC',pushes=[],pops=[])
    called=[]
    monkeypatch.setattr(shared,'MAX_SHADOW_TRANSFERS',100)
    monkeypatch.setattr(stream,'prepare_streaming',lambda p,e,**kwargs: called.append((p,e)))
    evaluator=NS(_graph=NS(subtasks=[task]))
    provider.prepare_shared(evaluator)
    assert called==[(provider,evaluator)]


def test_actual_budget_overrun_retries_streaming_even_when_projection_fits(monkeypatch):
    from dataclasses import dataclass, field
    from types import SimpleNamespace as NS
    from core.common.entity import MemLoc, DType
    from core.frontend.ir.mir.core import MirOp
    from core.frontend.ir.mir.effects import Effect, TensorRegion
    import core.backend.evaluation.l2_shared as shared
    import core.backend.evaluation.l2_stream as stream
    op=MirOp('ts.copy',effects=[Effect.read(TensorRegion('A',(0,),(16,),MemLoc.GM,DType.FP16))])
    @dataclass
    class Task:
        task_attrs:dict=field(default_factory=lambda:{'hivm_dynamic_block_idx':True,'launch_aic_core_count':2})
        core_type:str='AIC'
        pushes:tuple=()
        pops:tuple=()
        index_env:dict=field(default_factory=dict)
        body:list=field(default_factory=lambda:[op])
    class Collector:
        def __init__(self,backend):self.transfers={};self.seen=set()
        def estimate(self,event):self.transfers[event.id]=[transfer(event.id,[(0,16)])]
    provider=object.__new__(shared.SharedL2DurationProvider)
    provider.backend=NS(eval_config=NS(l2_cache=L2CachePolicy('sdcm','auto')))
    provider.transfers={0:[transfer(0,[(0,16)])]}
    evaluator=NS(_graph=NS(subtasks=[Task()]),_next_event_id=1)
    evaluator._iter_ops=lambda *args: iter((op,{}) for _ in range(4))
    def event(*args):
        result=NS(id=evaluator._next_event_id);evaluator._next_event_id+=1;return result
    evaluator._event_from_op=event
    called=[]
    monkeypatch.setattr(shared,'MAX_SHADOW_TRANSFERS',3)
    monkeypatch.setattr(shared,'SDCMDurationProvider',Collector)
    monkeypatch.setattr(stream,'prepare_streaming',lambda p,e,**kwargs:called.append(e._next_event_id))
    provider.prepare_shared(evaluator)
    assert called==[1]
    assert provider.transfers[0][0].key==(0,0)
