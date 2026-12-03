"""Final review: explicit policies, strict diagnostics and bounded replay."""
from types import SimpleNamespace as NS
from dataclasses import replace
import pytest
from core.common.backend_config import L2CachePolicy
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTask, SubTaskGraph
from core.frontend.ir.mir.core import MirOp, ForOp, IndexVar
from core.frontend.ir.mir.effects import TensorRegion, Effect
from core.common.entity import DType, MemLoc


@pytest.mark.parametrize('enabled',[False,True])
def test_explicit_policy_preserves_nondefault_options(enabled):
    from core.common.backend_config import EvalConfig
    policy={'model':'sdcm' if enabled else 'off','shared_max_seconds':3.0}
    if enabled:policy['shared_mode']='replay'
    result=EvalConfig(l2_cache=policy).l2_cache
    for key,value in policy.items():assert getattr(result,key)==value


@pytest.mark.parametrize('sdcm',[False,True])
def test_strict_rejects_experimental_overlap_before_evaluation(sdcm):
    from tests.ut.core.backend.evaluation.test_l2_sdcm import backend,repeated_copy
    from core.backend.evaluation.engine import evaluate
    from core.backend.evaluation.request import EvaluationRequest
    from core.backend.planning import DefaultExecutionPlanner
    from core.frontend.dsl.ast_to_mir import dsl_to_mir
    b=backend(enabled=sdcm)
    b=replace(b,eval_config=replace(b.eval_config,strict_costmodel_status=True))
    module=dsl_to_mir(repeated_copy)
    plan=DefaultExecutionPlanner(cv_group_num=b.cv_group_num,aiv_lanes_per_group=b.aiv_lanes_per_group).build_func(module.funcs[0])
    with pytest.raises(RuntimeError,match='experimental_copy_overlap'):
        evaluate(module,EvaluationRequest(backend=b,execution=plan))
    b=replace(b,eval_config=replace(b.eval_config,copy_overlap=False))
    assert evaluate(module,EvaluationRequest(backend=b,execution=plan)).latency>0


def fixture(monkeypatch,policy,empty_loop=False):
    from core.backend.evaluation.l2_access import L2Transfer
    from core.backend.evaluation.l2_shared import SharedL2DurationProvider
    import core.backend.evaluation.l2_shared as eager
    import core.backend.evaluation.l2_stream as stream
    op=MirOp('ts.copy',effects=[Effect.read(TensorRegion('A',(0,),(8,),MemLoc.GM,DType.FP16))])
    body=[ForOp(IndexVar('i'),0,2,body=[op])]
    if empty_loop:body.insert(0,ForOp(IndexVar('empty'),0,10000,body=[]))
    task=SubTask('task','task',(),{'hivm_block_idx':0},'AIV',0,0,body,
                 task_attrs={'hivm_dynamic_block_idx':True,'launch_aiv_core_count':2})
    ev=EventEvaluator();ev._reset_runtime_state()
    ev._graph=SubTaskGraph([task],{})
    ev.execution_plan=NS(ordering=NS(subtask_order=['task']))
    ev._pending_events={100:NS(subtask_id='task'),101:NS(subtask_id='task')}
    def event(op,task,env):
        i=ev._next_event_id;ev._next_event_id+=1
        return NS(id=i,iteration=env['i'],subtask_id='task')
    ev._event_from_op=event
    def transfer(key,index):return L2Transfer(key,'read',('A',),((16*index,16*index+16),),())
    class Collector:
        def __init__(self,backend):self.transfers={};self.seen=set()
        def describe(self,event):return [transfer((event.id,0),event.iteration)]
        def estimate(self,event):self.transfers[event.id]=self.describe(event)
    monkeypatch.setattr(eager,'SDCMDurationProvider',Collector)
    monkeypatch.setattr(stream,'SDCMDurationProvider',Collector)
    p=object.__new__(SharedL2DurationProvider)
    p.backend=NS(eval_config=NS(l2_cache=policy));p.shared_metadata={};p.shared_results=None
    p.transfers={100:[transfer((100,0),0)],101:[transfer((101,0),1)]}
    p.arc_config=NS(l2_model_sdcm=NS(effective_capacity_bytes=lambda:1024,associativity=4))
    p.history=object()
    return p,ev


@pytest.mark.parametrize('streaming',[False,True])
@pytest.mark.parametrize('budget', ['steps','intervals','time','empty_loop'])
def test_both_collection_paths_enforce_policy(monkeypatch,streaming,budget):
    import core.backend.evaluation.l2_stream as stream
    options={'shared_max_steps':1} if budget in {'steps','empty_loop'} else ({'shared_max_intervals':1} if budget=='intervals' else {'shared_max_seconds':1.0})
    p,ev=fixture(monkeypatch,L2CachePolicy('sdcm','replay',**options),empty_loop=budget=='empty_loop')
    history=p.history
    if budget == 'time':
        # Advance deterministically, including on platforms with coarse clocks.
        from itertools import count
        clock = count(0, 2)
        monkeypatch.setattr(stream.time, 'monotonic', lambda: next(clock))
    if streaming:stream.prepare_streaming(p,ev)
    else:p.prepare_shared(ev)
    assert p.shared_metadata['shared_status']=='unsupported'
    assert 'budget' in p.shared_metadata['reason']
    assert p.shared_results is None and p.history is history


@pytest.mark.parametrize('streaming',[False,True])
def test_sufficient_budget_keeps_replay_result(monkeypatch,streaming):
    from core.backend.evaluation.l2_stream import prepare_streaming
    p,ev=fixture(monkeypatch,L2CachePolicy('sdcm','replay'))
    if streaming:prepare_streaming(p,ev)
    else:p.prepare_shared(ev)
    assert p.shared_metadata['shared_status']=='estimated'
    assert p.shared_results[(100,0)].probability==0
    assert p.shared_results[(101,0)].probability==0


@pytest.mark.parametrize('streaming', [False, True])
def test_shadow_scalar_assignment_executes_once(monkeypatch, streaming):
    from core.frontend.ir.mir.scalar import ScalarAssign
    from core.backend.evaluation.l2_stream import prepare_streaming
    provider, evaluator = fixture(monkeypatch, L2CachePolicy('sdcm', 'replay'))
    task = evaluator._graph.subtasks[0]
    loop = task.body[0]
    copy_op = loop.body[0]
    copy_op.effects = [Effect.read(TensorRegion('A', ('x',), (8,), MemLoc.GM, DType.FP16))]
    loop.body.insert(0, MirOp('ts.scalar_aiv', scalar_effect=ScalarAssign('x', 'x + 1')))
    loop.body.insert(0, MirOp('ts.scalar_aiv', scalar_effect=ScalarAssign('x', 'i')))
    original = evaluator._event_from_op
    observed = []
    def capture(op, shadow, env):
        observed.append((shadow.index_env['hivm_block_idx'], env['i'], env['x']))
        return original(op, shadow, env)
    evaluator._event_from_op = capture
    if streaming:
        prepare_streaming(provider, evaluator)
    else:
        provider.prepare_shared(evaluator)
    assert provider.shared_metadata['shared_status'] == 'estimated'
    assert observed
    assert all(value == iteration + 1 for _, iteration, value in observed)
