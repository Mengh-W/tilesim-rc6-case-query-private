"""Separate search/validation budgets and analysis-only HiVM launch expansion."""
from dataclasses import replace
from types import SimpleNamespace

import pytest
import core.backend.evaluation.budget as budget_module
import core.performance_analysis.load_balance.search as search_module
from core.backend.evaluation.budget import EvaluationBudgetExceeded
from core.performance_analysis.load_balance.analyzer import analyze_load_balance, _measure

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, resolve_backend
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning.subtask_graph import SubTaskGraph
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.pipeline.basic_operator import OutputOptions
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim
from core.performance_analysis.load_balance.search import search_placements
from tests.ut.core.backend.evaluation.test_hivm_shared_state import text, Durations


def backend():
    result = resolve_backend(BackendConfig(target=BuiltinHardwareTarget(
        ArchName.N910B1, aic_core_num=3, aiv_core_num=6)))
    return replace(result, eval_config=replace(result.eval_config,
        copy_overlap=False, l2_cache=replace(result.eval_config.l2_cache, model='off')))


def source():
    return text().replace(' %c0 = arith.constant 0 : index', ''' %blocks = arith.constant 3 : i32
 annotation.mark %blocks {logical_block_num} : i32
 %block = hivm.hir.get_block_idx -> i64
 %c0 = arith.constant 0 : index''')


def retained():
    return hivm_to_eng_sim(source(), backend(), param=SimpleNamespace(
        output=OutputOptions(retain_trace=False, retain_analysis_inputs=True)))


def test_ordinary_prediction_keeps_representative_path_and_is_not_mutated():
    param = SimpleNamespace(output=OutputOptions(retain_trace=False))
    query = hivm_to_eng_sim(source(), backend(), param=param)
    result = retained()
    assert not query.mir_inputs
    assert result.latency == query.latency
    item = result.mir_inputs[0]
    original = repr(item.module)
    plan = item.evaluation_request.execution
    full = item.load_balance_factory(16)
    graph = SubTaskGraph.from_func(full.module.funcs[0], 3, 2,
        placement_bindings=full.evaluation_request.execution.placement.bindings, symbols=full.symbols)
    assert len(graph.subtasks) == 9
    for group in range(3):
        members = [t for t in graph.subtasks if t.cv_group == group]
        assert len(members) == 3
        assert {t.index_env['hivm_block_idx'] for t in members} == {group}
        assert sorted(t.lane for t in members if t.core_type == 'AIV') == [0, 1]
    evaluator = EventEvaluator(cv_group_num=3, duration_provider=Durations(),
        execution_plan=full.evaluation_request.execution, retain_trace=True)
    evaluated = evaluator.run_func(full.module.funcs[0])
    assert evaluated.operator_result.latency > 0
    assert repr(item.module) == original
    assert item.evaluation_request.execution == plan
    with pytest.raises(ValueError, match='budget'):
        item.load_balance_factory(8)


def test_missing_launch_count_is_not_guessed():
    with pytest.raises(ValueError, match='logical_block_num'):
        build_mir_from_hivm(text(), SimpleNamespace(), backend(), full_grid=True)


def test_duplicate_task_identity_is_rejected():
    graph = SimpleNamespace(subtasks=[SimpleNamespace(id='same'), SimpleNamespace(id='same')])
    with pytest.raises(ValueError, match='unique expanded task identities'):
        _measure(graph, [], backend())


def test_search_finishes_surrogate_phase_before_any_full_validation(monkeypatch):
    calls = []
    scores = []
    original_neighbors = search_module._neighbors
    def neighbors(*args):
        assert not calls, 'full simulation must not be interleaved with neighborhood search'
        for row in original_neighbors(*args):
            scores.append(row)
            yield row
    monkeypatch.setattr(search_module, '_neighbors', neighbors)
    baseline = SimpleNamespace(latency=10)
    def evaluate(assignment):
        calls.append(assignment)
        return SimpleNamespace(latency=11)
    best, result, report = search_placements([0,0,0,1,1], [0,1,0,1,0], [5,4,3,2,1],
        2, evaluate, baseline, max_search_rounds=8)
    assert len(scores) > len(calls)
    assert len(calls) <= 2
    assert report['full_simulations_during_search'] == 0
    assert report['evaluations'] <= 3
    assert result is baseline
    assert best == (0,0,0,1,1)


def test_analysis_execution_budget_reports_incomplete_without_fake_load():
    result = retained()
    report = analyze_load_balance(SimpleNamespace(mir_inputs=result.mir_inputs),
        {'load_balance': {'max_workload_steps': 1}})
    stage = report['details']['stages'][0]
    assert stage['status'] == 'budget_exceeded'
    assert stage['measurement_scope'] == 'incomplete'
    assert stage['current_max_to_mean_load'] is None
    assert 'candidate_latency_us' not in stage
    assert 'current_cores' not in stage


def test_candidate_budget_does_not_discard_verified_incumbent():
    baseline = SimpleNamespace(latency=10)
    def exhausted(_):
        raise EvaluationBudgetExceeded('limit')
    best, result, report = search_placements([0,0,1], [0,1,0], [3,2,1], 2, exhausted, baseline)
    assert result is baseline
    assert best == (0,0,1)
    assert report['stop_reason'] == 'simulation_budget_exceeded'
    assert report['evaluations'] == 1
    assert report['attempted_evaluations'] == 2


def test_execution_time_limit_uses_monotonic_clock(monkeypatch):
    now = [10.0]
    monkeypatch.setattr(budget_module.time, 'monotonic', lambda: now[0])
    limit = budget_module.ExecutionBudget(max_seconds=1)
    now[0] = 12.0
    with pytest.raises(budget_module.EvaluationBudgetExceeded, match='wall-time'):
        limit.step()


def test_scalar_only_hivm_is_not_a_matrix_workload():
    result = retained()
    report = analyze_load_balance(SimpleNamespace(mir_inputs=result.mir_inputs), {})
    stage = report['details']['stages'][0]
    assert stage['status'] == 'not_applicable'
    assert stage['measurement_scope'] == 'incomplete'
    assert 'No executed AIC' in stage['reason']
    assert 'current_cores' not in stage
    assert stage['current_max_to_mean_load'] is None
    assert 'candidate_bindings' not in stage
    assert report['findings'] == []
