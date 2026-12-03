"""Experimental additive search and explicit logical-loop accounting."""
import pytest

from core.backend.evaluation.evaluator import EventEvaluator
from core.frontend.ir.mir.core import ForOp, IndexVar
from core.performance_analysis.load_balance.workload_search import _loads, _score, _neighbor, search_workload
from core.performance_analysis.load_balance.hivm_workload import analyze_hivm_workload
from tests.ut.test_hivm_aic_workload import OPTIONS, item_for, matrix


def units(weights, cores):
    return [dict(task_id=str(i), matrix_scalar_ops=w, aic_core_id=c)
            for i, (w, c) in enumerate(zip(weights, cores))]


@pytest.mark.parametrize('mode', ['move', 'swap'])
def test_delta_neighbor_matches_exhaustive_scoring(mode):
    weights, assignment = [11, 7, 5, 3, 2], [0, 0, 1, 2, 2]
    candidates = [assignment]
    for i in range(len(weights)):
        for j in range(3 if mode == 'move' else len(weights)):
            candidate = list(assignment)
            if mode == 'move':
                candidate[i] = j
            else:
                candidate[i], candidate[j] = candidate[j], candidate[i]
            candidates.append(candidate)
    expected = min(_score(_loads(c, weights, 3)) for c in candidates)
    result, count, _, truncated = _neighbor(assignment, weights, 3, mode, 1000)
    assert _score(_loads(result, weights, 3)) == expected
    assert count <= 1000 and not truncated


@pytest.mark.parametrize('budget', [1, 10, 10000])
def test_search_keeps_both_seeds_and_obeys_budget(budget):
    task_list = units([9, 8, 7, 6, 5, 4], [0, 0, 0, 1, 1, 2])
    result = search_workload(task_list, 3, max_neighbors=budget)
    assert result == search_workload(task_list, 3, max_neighbors=budget)
    assert result['candidate_max_matrix_scalar_ops'] <= min(
        result['current_max_matrix_scalar_ops'], result['lpt_max_matrix_scalar_ops'])
    assert result['neighbor_evaluations'] <= budget
    assert len(result['candidate_task_assignment']) == len(task_list)
    assert result['event_simulations'] == 0
    assert not result['safety_checked'] and not result['latency_verified']


def test_equal_and_zero_work_keeps_original():
    for weights in ([3, 3, 3], [0, 0, 0]):
        result = search_workload(units(weights, [2, 0, 1]), 3)
        assert result['selected_is_original']
        assert result['additive_optimality_proven']


def test_logical_loop_preserves_zero_work_and_original_mir(monkeypatch):
    body = [ForOp(IndexVar('q'), 'block', 6, 3,
                  body=[ForOp(IndexVar('k'), 0, 'q', body=[matrix()])])]
    item = item_for(body)
    before = repr(item.module)
    def forbidden(*args, **kwargs):
        raise AssertionError('Experimental workload search must not simulate')
    monkeypatch.setattr(EventEvaluator, '_event_from_op', forbidden)
    report = analyze_hivm_workload(item, dict(OPTIONS, workload_task_index='q'))
    assert report['status'] == 'estimated_only', report
    search = report['workload_search']
    assert [t['matrix_scalar_ops'] for t in search['logical_tasks']] == [i*1024 for i in range(6)]
    assert [t['aic_core_id'] for t in search['logical_tasks']] == [0, 1, 2, 0, 1, 2]
    assert search['candidate_max_matrix_scalar_ops'] <= search['current_max_matrix_scalar_ops']
    assert repr(item.module) == before


def test_missing_boundary_is_explicit():
    report = analyze_hivm_workload(item_for([matrix()]), dict(OPTIONS, workload_task_index='missing'))
    assert report['status'] == 'not_applicable'
    assert 'workload_search' not in report
