"""HiVM work accounting follows control semantics without predicting latency."""
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.request import EvaluationRequest, EvalInputs
from core.backend.planning.default_planner import DefaultExecutionPlanner
from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import BackendConfig, resolve_backend
from core.frontend.ir.mir.core import Module, FuncOp, TaskOp, IndexVar, ForOp, IfOp, MirOp, Value
from core.pipeline.basic_operator import MirAnalysisInput
from core.pipeline.hivm.hivm_to_eng_sim import _full_grid_analysis_input
from core.performance_analysis.load_balance.hivm_workload import analyze_hivm_workload
from core.performance_analysis.report import export_bottleneck_report
from tests.ut.core.backend.evaluation.test_hivm_shared_state import text, Durations


OPTIONS = dict(max_workload_steps=100000, max_workload_seconds=10, min_improvement_ratio=.01)


def matrix(m=4, n=8, k=16, transpose_a=False, transpose_b=False):
    def tensor(name, shape):
        return Value(name, attrs={'shape': shape, 'dtype': 'float16', 'mem_loc': 'L1'})
    a = tensor('a', [k,m] if transpose_a else [m,k])
    b = tensor('b', [n,k] if transpose_b else [k,n])
    return MirOp('ts.gemm', inputs=[a,b], outputs=[tensor('c',[m,n])],
                 attrs={'transpose_a':transpose_a, 'transpose_b':transpose_b})


def hardware():
    return resolve_backend(BackendConfig(target=BuiltinHardwareTarget(
        ArchName.N910B1,aic_core_num=3,aiv_core_num=6)))


def item_for(body, symbols=None):
    backend = hardware()
    symbols = symbols or SymbolEnv()
    task = TaskOp('kernel',[IndexVar('block')],[3],body,
                  attrs={'core_type':'AIC','hivm_strict_semantics':True,'hivm_full_grid':True})
    module = Module([FuncOp('test',body=[task])])
    plan = DefaultExecutionPlanner(cv_group_num=3, aiv_lanes_per_group=2, symbols=symbols).build_func(module.funcs[0])
    return MirAnalysisInput(module,backend,symbols,EvaluationRequest(
        backend=backend,inputs=EvalInputs(symbols=symbols),execution=plan))


def test_data_dependent_loop_counts_no_events_and_no_mutation(monkeypatch):
    loop = ForOp(IndexVar('i'), 0, 'weights[block]', body=[matrix()])
    item = item_for([loop],SymbolEnv({'weights':[1,3,0]}))
    before = repr(item.module)
    def forbidden(*args,**kwargs):
        raise AssertionError('workload accounting must not build or schedule events')
    monkeypatch.setattr(EventEvaluator, '_event_from_op', forbidden)
    report = analyze_hivm_workload(item,OPTIONS)
    assert report['status'] == 'estimated_only'
    assert [c['matrix_instruction_count'] for c in report['current_cores']] == [1,3,0]
    assert [c['matrix_scalar_ops'] for c in report['current_cores']] == [1024,3072,0]
    assert report['current_max_to_mean_load'] == pytest.approx(2.25)
    assert report['workload_cache']['hits'] == 3
    assert report['event_simulations'] == 0
    assert 'candidate_bindings' not in report and 'candidate_latency_us' not in report
    assert repr(item.module) == before
    changed = replace(item, symbols=SymbolEnv({'weights':[2,0,1]}))
    changed = replace(changed, evaluation_request=replace(item.evaluation_request,
        inputs=EvalInputs(symbols=changed.symbols)))
    next_report = analyze_hivm_workload(changed,OPTIONS)
    assert [c['matrix_instruction_count'] for c in next_report['current_cores']] == [2,0,1]


@pytest.mark.parametrize('ta,tb',[(False,False),(False,True),(True,False),(True,True)])
def test_shapes_transpose_and_branch_work(ta,tb):
    item = item_for([IfOp('block == 1',then_body=[matrix(3,5,7,ta,tb)],else_body=[matrix(2,4,8)])])
    report = analyze_hivm_workload(item,OPTIONS)
    assert report['status'] == 'estimated_only'
    assert [c['matrix_scalar_ops'] for c in report['current_cores']] == [128,210,128]
    assert len(report['matrix_features']) == 2


@pytest.mark.parametrize('body,reason', [
    ([matrix('missing')],'matrix dimension'),
    ([MirOp('ts.conv2d')],'Unsupported AIC matrix'),
    ([], 'No executed AIC'),
])
def test_unknown_work_is_not_silently_zero(body,reason):
    report = analyze_hivm_workload(item_for(body),OPTIONS)
    assert report['status'] == 'not_applicable'
    assert 'current_cores' not in report
    assert report['current_max_to_mean_load'] is None
    assert reason in report['reason']


def test_budget_does_not_publish_partial_load():
    item=item_for([ForOp(IndexVar('i'),0,100,body=[matrix()])])
    report=analyze_hivm_workload(item,{**OPTIONS,'max_workload_steps':2})
    assert report['status'] == 'budget_exceeded'
    assert 'current_cores' not in report


def test_cooperative_scalar_state_matches_full_interpreter_counts(monkeypatch):
    source=text().replace(' %c0 = arith.constant 0 : index', ''' %blocks = arith.constant 3 : i32
 annotation.mark %blocks {logical_block_num} : i32
 %c0 = arith.constant 0 : index''')
    backend=hardware()
    symbols=SymbolEnv()
    original=MirAnalysisInput(None,backend,symbols,EvaluationRequest(backend=backend))
    item=_full_grid_analysis_input(source,SimpleNamespace(),original,20)
    cube=item.module.funcs[0].body[0]
    outer=next(n for n in cube.body if isinstance(n,ForOp))
    inner=next(n for n in outer.body if isinstance(n,ForOp))
    inner.body.append(matrix())
    # Each lane increments its shared counter: 2+4+6 matrix ops per core.
    evaluator=EventEvaluator(cv_group_num=3,duration_provider=Durations(),
        execution_plan=item.evaluation_request.execution,retain_events=True)
    full=evaluator.run_func(item.module.funcs[0])
    real_count=sum(e.op_code.name == 'GEMM' for e in full.events)
    def forbidden(*args,**kwargs):
        raise AssertionError('no event conversion in lightweight path')
    monkeypatch.setattr(EventEvaluator,'_event_from_op',forbidden)
    report=analyze_hivm_workload(item,OPTIONS)
    assert report['status'] == 'estimated_only'
    assert report['matrix_instruction_count'] == real_count == 36
    assert [c['matrix_instruction_count'] for c in report['current_cores']] == [12,12,12]


def test_five_field_summary_marks_workload_units_and_unknown_strategy(tmp_path):
    stage=analyze_hivm_workload(item_for([matrix()]),OPTIONS)
    report=dict(analyses={'load_balance':dict(stages=[stage])},findings=[],analyzed_types=['load_balance'])
    summary=export_bottleneck_report(report,tmp_path)[0]
    assert set(summary)=={'type','status','has_better_strategy','optimization_description','details_file'}
    assert summary['status']=='estimated_only'
    assert summary['has_better_strategy'] is None
    assert 'matrix' in summary['optimization_description']
    assert 'not a latency' in summary['optimization_description']


def test_mmad_accumulator_is_not_counted_as_a_matrix_input():
    op=matrix(3,5,7)
    op=replace(op,op='ts.mmad',inputs=[op.outputs[0],*op.inputs])
    report=analyze_hivm_workload(item_for([op]),OPTIONS)
    assert report['status']=='estimated_only'
    assert [c['matrix_scalar_ops'] for c in report['current_cores']]==[210]*3


def test_unsupported_matrix_on_inactive_branch_is_not_counted():
    item=item_for([IfOp('block < 3',then_body=[matrix()],else_body=[MirOp('ts.conv2d')])])
    report=analyze_hivm_workload(item,OPTIONS)
    assert report['status']=='estimated_only'
    assert report['matrix_instruction_count']==3
