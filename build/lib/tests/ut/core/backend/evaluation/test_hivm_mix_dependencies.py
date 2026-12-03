"""Task names and launch labels cannot prove cross-task memory ordering."""
from types import SimpleNamespace as NS
import pytest
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.hivm_shared_state import _CrossTaskMemoryAudit, validate_topology
from core.backend.planning.subtask_graph import SubTask, SubTaskGraph
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.core import MirOp
from core.frontend.ir.mir.effects import TensorRegion, Effect
from core.frontend.ir.mir.event_view import Event, PredecessorKind


REGION = TensorRegion('shared', (0,), (16,), MemLoc.GM, DType.FP16)


@pytest.mark.parametrize('names', [('writer','reader'), ('example_mix_aic_task()','example_mix_aiv_task()')])
def test_plain_aiv_tasks_cannot_bypass_hazards_by_name(names):
    tasks = [SubTask(n,n,(),{},'AIV',0,0,[MirOp('ts.copy',effects=[e])])
             for n,e in zip(names,[Effect.write(REGION),Effect.read(REGION)])]
    with pytest.raises(RuntimeError, match='CrossTaskMemoryDependencyError'):
        EventEvaluator()._verify_no_bare_cross_task_memory(SubTaskGraph(tasks,{}),{n:set() for n in names})


def test_launch_metadata_without_complete_topology_is_not_an_exemption():
    task = SubTask('fake','fake',(),{},'AIV',0,0,[], task_attrs={'hivm_shared_state':True,'hivm_mix_launch':'fake'})
    with pytest.raises(ValueError, match='Incomplete'):
        validate_topology(SubTaskGraph([task],{}),2)


@pytest.mark.parametrize('ordered', [False, True])
@pytest.mark.parametrize('kind', ['RAW','WAR','WAW'])
def test_actual_gm_conflict_requires_completion_path(ordered,kind):
    audit = _CrossTaskMemoryAudit(EventEvaluator())
    first = Event(0,TileOpCode.COPY, subtask_id='cube',
                  reads=[REGION] if kind=='WAR' else [], writes=[] if kind=='WAR' else [REGION])
    second = Event(2,TileOpCode.COPY, subtask_id='vector',
                   reads=[REGION] if kind=='RAW' else [], writes=[] if kind=='RAW' else [REGION])
    audit.check(first)
    if ordered:
        flag=Event(1,TileOpCode.SET_FLAG,subtask_id='cube')
        flag.add_predecessor(0,PredecessorKind.SYNC,'source pipe')
        audit.check(flag)
        second.add_predecessor(1,PredecessorKind.SYNC,'directed wait')
        audit.check(second)
    else:
        with pytest.raises(RuntimeError,match='completion synchronization'):
            audit.check(second)


def test_issue_dependency_does_not_prove_transfer_completion():
    audit=_CrossTaskMemoryAudit(EventEvaluator())
    audit.check(Event(0,TileOpCode.COPY,subtask_id='a',writes=[REGION]))
    event=Event(1,TileOpCode.COPY,subtask_id='b',reads=[REGION])
    event.add_predecessor(0,PredecessorKind.ISSUE,'issue only')
    with pytest.raises(RuntimeError,match='completion synchronization'):
        audit.check(event)


@pytest.mark.parametrize('read_after_wait',[False,True])
def test_cooperative_executor_audits_real_gm_order(monkeypatch,read_after_wait):
    from tests.ut.core.backend.evaluation import test_hivm_shared_state as shared
    from core.frontend.ir.mir.core import ForOp
    original=shared.build_mir_from_hivm
    def build(*args,**kwargs):
        module=original(*args,**kwargs)
        cube,vector=module.funcs[0].body
        cube.body.insert(0,MirOp('ts.scalar_aic',effects=[Effect.write(REGION)]))
        loop=next(n for n in vector.body if isinstance(n,ForOp))
        loop.body.insert(1 if read_after_wait else 0,MirOp('ts.scalar_aiv',effects=[Effect.read(REGION)]))
        return module
    monkeypatch.setattr(shared,'build_mir_from_hivm',build)
    if read_after_wait:
        shared.run(shared.text())
    else:
        with pytest.raises(RuntimeError,match='completion synchronization'):
            shared.run(shared.text())


def test_preflight_does_not_bind_runtime_local_double_buffer_selection():
    from dataclasses import replace
    region = replace(REGION, mem_loc=MemLoc.L1, attrs={'local_selection':('unknown', {}, {})})
    task = SubTask('t','t',(),{},'AIC',0,0,[MirOp('ts.copy',effects=[Effect.write(region)])],task_attrs={'hivm_shared_state': True})
    evaluator = EventEvaluator()
    summary = evaluator._summarize_subtask_accesses(task)
    assert not summary.reads and not summary.writes


def test_preflight_preserves_both_unknown_gm_selection_branches(monkeypatch):
    from dataclasses import replace
    region = replace(REGION, attrs={'gm_selection':('unknown', {'root':'yes'}, {'root':'no'})})
    task = SubTask('t','t',(),{},'AIC',0,0,[MirOp('ts.copy',effects=[Effect.read(region)])],task_attrs={'hivm_shared_state': True})
    evaluator = EventEvaluator()
    monkeypatch.setattr(evaluator, '_bind_region', lambda r,*args: r)
    summary = evaluator._summarize_subtask_accesses(task)
    assert [r.attrs['root'] for r in summary.reads] == ['yes','no']
    assert all('gm_selection' not in r.attrs for r in summary.reads)


def test_compiled_condition_rechecks_changing_runtime_values():
    evaluator=EventEvaluator()
    # The normal run initializes this expression cache before walking MIR.
    evaluator._dim_code={}
    task=SubTask('t','t',(),{},'AIC',0,0,[],task_attrs={'hivm_strict_semantics':True})
    assert evaluator._eval_condition('slot == 1',task,{'slot':1}) is True
    compiled=evaluator._dim_code['slot == 1']
    assert evaluator._eval_condition('slot == 1',task,{'slot':0}) is False
    assert evaluator._dim_code['slot == 1'] is compiled
    with pytest.raises(ValueError, match='Unresolved HiVM condition'):
        evaluator._eval_condition('slot == 1',task,{})
