"""Control-region preservation and bounded, failure-tolerant COPY validation."""
from copy import deepcopy
from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.backend.evaluation import engine
from core.backend.evaluation.budget import EvaluationBudgetExceeded
from core.frontend.ir.mir.core import WhileOp, IndexVar, MirOp, SourceLoc
from core.frontend.ir.mir.scalar import WhileControl
from core.frontend.ir.mir.effects import Effect
from core.performance_analysis.small_packets import analyze_small_packets
from core.performance_analysis.small_packets_replay import merged_program, apply_plans, compare_candidate
from core.performance_analysis.report import export_bottleneck_report
from tests.ut.test_small_packets_replay import program, context


def while_program(split):
    module = program()
    task = module.funcs[0].body[0]
    task.body = [WhileOp(index=IndexVar('iteration'), start=0, end=1, body=task.body,
        control=WhileControl(initial=(0,), before_names=('i',), before_count=split,
            condition='i < 2', forwarded=('i',), after_names=('j',),
            yields=('j+1',), results=('result',)))]
    return module


@pytest.mark.parametrize('split', [0, 1, 2])
def test_while_merges_preserve_region_and_transfer_count(split):
    module = while_program(split)
    original = deepcopy(module)
    request = context(module, collect_small_packets=True).mir_inputs[0].evaluation_request
    baseline = engine.evaluate(module, request)
    plans = merged_program(module, baseline.tuning_result['small_packets']['records'])
    assert len(plans) == (0 if split == 1 else 1)
    candidate = apply_plans(module, plans)
    result = engine.evaluate(candidate, request)
    assert result.data_transfer == baseline.data_transfer
    assert candidate.funcs[0].body[0].body[0].control.before_count == (1 if split == 2 else split)
    assert module == original


def test_baseline_budget_returns_incomplete_without_latency(tmp_path):
    result = analyze_small_packets(context(program()), {'small_packets': {'max_simulation_steps': 1}})
    stage = result['details']['stages'][0]
    assert stage['status'] == 'budget_exceeded'
    assert 'current_latency_us' not in stage
    exported = export_bottleneck_report({'analyses': {'small_packets': result['details']}}, tmp_path)[0]
    assert exported['has_better_strategy'] is None


@pytest.mark.parametrize('options', [dict(max_simulation_steps=0), dict(max_simulation_steps=True),
    dict(max_simulation_seconds=float('nan')), dict(max_simulation_seconds=0)])
def test_invalid_execution_limits(options):
    with pytest.raises(ValueError):
        analyze_small_packets(context(program()), {'small_packets': options})


@pytest.mark.parametrize('error,status', [(ValueError('unsupported'), 'candidates_failed'),
    (NotImplementedError('unsupported'), 'candidates_failed'),
    (EvaluationBudgetExceeded('timeout'), 'budget_exceeded')])
def test_failed_candidate_preserves_detection(monkeypatch, tmp_path, error, status):
    real = engine.evaluate
    calls = []
    def evaluate(module, request):
        calls.append(request)
        if len(calls) > 1:
            raise error
        return real(module, request)
    monkeypatch.setattr(engine, 'evaluate', evaluate)
    report = analyze_small_packets(context(program()), {})
    stage = report['details']['stages'][0]
    assert stage['status'] == status and stage['records']
    assert stage['current_latency_us'] > 0
    assert 'candidate_latency_us' not in stage
    assert stage['candidate_failures'][0]['reason'] in ('unsupported', 'timeout')
    assert all(r.options.max_execution_steps == 200000 and r.options.max_execution_seconds == 60 for r in calls)
    point = export_bottleneck_report({'analyses': {'small_packets': report['details']}}, tmp_path)[0]
    assert point['has_better_strategy'] is None


def test_best_candidate_survives_later_timeout(monkeypatch):
    module = program()
    body = module.funcs[0].body[0].body
    extra = deepcopy(body)
    for i, op in enumerate(extra):
        op.loc = SourceLoc('original.mlir', i + 4, 1)
        op.effects = [Effect.read(replace(op.effects[0].region, offsets=(16+i*8,))),
                      Effect.write(replace(op.effects[1].region, offsets=(16+i*8,)))]
    body.extend([MirOp('ts.barrier'), *extra])
    request = context(module, collect_small_packets=True).mir_inputs[0].evaluation_request
    baseline = engine.evaluate(module, request)
    report = deepcopy(baseline.tuning_result['small_packets'])
    calls = []
    def evaluate(*args):
        calls.append(1)
        if len(calls) == 2:
            raise EvaluationBudgetExceeded('timeout')
        return SimpleNamespace(latency=baseline.latency / 2)
    monkeypatch.setattr(engine, 'evaluate', evaluate)
    compare_candidate(SimpleNamespace(module=module), request, baseline, report)
    assert len(calls) == 2
    assert report['status'] == 'improvement_found'
    assert report['candidate_latency_us'] == baseline.latency / 2
    assert report['candidate_solution']['selected_merge_group_ids'] == [0, 1]
    assert report['search']['stop_reason'] == 'simulation_budget_exceeded'


def test_unexpected_candidate_errors_propagate(monkeypatch):
    real = engine.evaluate
    calls = []
    def evaluate(module, request):
        calls.append(1)
        if len(calls) > 1:
            raise AttributeError('internal bug')
        return real(module, request)
    monkeypatch.setattr(engine, 'evaluate', evaluate)
    with pytest.raises(AttributeError, match='internal bug'):
        analyze_small_packets(context(program()), {})
