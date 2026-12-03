"""Regression coverage for PR 166 correctness and bounded-search fixes."""
from types import MappingProxyType, SimpleNamespace
import random

import pytest
import tilesim as ts
import core.performance_analysis.load_balance.analyzer as analyzer
from core.backend.evaluation.budget import EvaluationBudgetExceeded
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.event_builder import _snapshot_elements
from core.frontend.ir.mir.scalar import ScalarSnapshot
from core.backend.planning import DefaultExecutionPlanner
from core.backend.planning.symbols import SymbolEnv
from core.frontend.adaptor.hivm.hivm_to_ir import build_mir_from_hivm
from core.performance_analysis.load_balance.search import _neighbors, _score, search_placements
from core.performance_analysis.report import export_bottleneck_report
from core.pipeline.basic_operator import OutputOptions
from core.pipeline.hivm.hivm_to_eng_sim import hivm_to_eng_sim
from tests.ut.test_phased_load_balance import backend, source
from tests.ut.test_load_balance import uniform_copy
from tests.ut.core.frontend.adaptor.hivm.test_review_storage_and_casts import FixedCosts


def test_retained_readonly_parameters():
    param = SimpleNamespace(tensor_data=MappingProxyType({}),
                            output=OutputOptions(retain_trace=False, retain_analysis_inputs=True))
    result = hivm_to_eng_sim(source(), backend(), param=param)
    assert result.mir_inputs[0].load_balance_factory(16).module


def test_indented_affine_definition():
    text = '  #map = affine_map<(d0) -> (d0 + 1)>\n' + source().replace(
        ' %c0 = arith.constant 0 : index',
        ' %c0 = arith.constant 0 : index\n %unused = affine.apply #map(%c0)')
    assert build_mir_from_hivm(text, None, backend()).funcs


@pytest.mark.parametrize('cast', [False, True])
def test_byte_view_control_data(cast):
    gm, ub = '#hivm.address_space<gm>', '#hivm.address_space<ub>'
    extra = (f'%cast = memref.reinterpret_cast %view to offset: [1], sizes: [1], strides: [1] : memref<2xi32, {gm}> to memref<1xi32, {gm}>'
             if cast else '')
    name, shape = ('%cast', 1) if cast else ('%view', 2)
    text = f'''func.func @test(%arg0: memref<12xi8, {gm}>) attributes {{hacc.entry, hivm.func_core_type = #hivm.func_core_type<AIV>}} {{
 %c0 = arith.constant 0 : index
 %c1 = arith.constant 1 : index
 %view = memref.view %arg0[4][] : memref<12xi8, {gm}> to memref<2xi32, {gm}>
 {extra}
 %buf = hivm.hir.pointer_cast(%c0) : memref<{shape}xi32, {ub}>
 hivm.hir.load ins({name} : memref<{shape}xi32, {gm}>) outs(%buf : memref<{shape}xi32, {ub}>)
 %n = memref.load %buf[%c0] : memref<{shape}xi32, {ub}>
 scf.for %i = %c0 to %n step %c1 {{
  %x = arith.addi %i, %c1 : index
 }}
 return
}}'''
    values = [7,0,0,0,9,0,0,0,11,0,0,0]
    param = SimpleNamespace(tensor_data={'%arg0': values},
                            gm_allocations={'%arg0': {'allocation': 'shared', 'byte_offset': 128}})
    module = build_mir_from_hivm(text, param, backend())
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(module.funcs[0])
    ev = EventEvaluator(duration_provider=FixedCosts(), execution_plan=plan,
                        symbols=SymbolEnv({'hivm_data_arg0': values}), retain_events=True)
    ev._reset_runtime_state()
    from_graph = analyzer.SubTaskGraph.from_func(module.funcs[0], 1, 2)
    seen = []
    for task in from_graph.subtasks:
        for op, env in ev._iter_ops(task.body, task):
            seen.extend(v for k,v in env.items() if k.startswith('hivm_metadata_snapshot'))
    assert seen
    assert all(v[0] == (11 if cast else 9) for v in seen)


def test_neighbor_incremental_score_matches_exhaustive():
    rng = random.Random(166)
    for _ in range(20):
        assignment = tuple(rng.randrange(4) for _ in range(8))
        weights = [rng.randrange(10) for _ in assignment]
        for mode in ('move', 'swap'):
            expected = []
            for i, source_core in enumerate(assignment):
                for j in (range(4) if mode == 'move' else range(i + 1, len(assignment))):
                    target = j if mode == 'move' else assignment[j]
                    if source_core == target:
                        continue
                    candidate = list(assignment)
                    candidate[i] = target
                    if mode == 'swap':
                        candidate[j] = source_core
                    expected.append(_score(candidate, weights, 4))
            assert min(_neighbors(assignment, weights, 4, mode, set())) == min(expected)


def test_neighbor_budget_is_independent_of_full_validation():
    original = tuple(i % 24 for i in range(256))
    _, _, report = search_placements(original, original[::-1], [1]*256, 24,
        lambda _: SimpleNamespace(latency=10), SimpleNamespace(latency=10), max_neighbors=123)
    assert report['surrogate_evaluations'] == 123
    assert report['surrogate_stop_reason'] == 'neighbor_budget_exhausted'
    assert report['evaluations'] <= 3


@pytest.mark.parametrize('latency,status', [(9, 'improvement_found'), (9.99, 'below_improvement_threshold')])
def test_completed_improvement_survives_later_timeout(monkeypatch, tmp_path, latency, status):
    real = analyzer.evaluate
    calls = []
    def evaluate(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise EvaluationBudgetExceeded('test timeout')
        result = real(*args, **kwargs)
        result.latency = 10 if len(calls) == 1 else latency
        return result
    monkeypatch.setattr(analyzer, 'evaluate', evaluate)
    prediction = ts.predict_operator(uniform_copy, bottleneck_analysis={'bottleneck_types': ['load_balance']})
    report = prediction.bottleneck_analysis
    stage = report['analyses']['load_balance']['stages'][0]
    assert len(calls) == 3
    assert stage['status'] == status
    assert stage['search']['stop_reason'] == 'simulation_budget_exceeded'
    assert bool(report['findings']) == (status == 'improvement_found')
    exported = export_bottleneck_report(report, tmp_path)[0]
    assert exported['status'] == status
    assert exported['has_better_strategy'] is True


def test_control_byte_snapshot_signed_values_and_bounds():
    metadata = ScalarSnapshot('result', 'input', 0, 1, 1, 4)
    assert _snapshot_elements([255, 255, 255, 255], 0, 1, metadata)[0] == (-1,)
    with pytest.raises(ValueError, match='byte range'):
        _snapshot_elements([0, 0, 0], 0, 1, metadata)
    metadata = ScalarSnapshot('result', 'input', 1, 1, 4, 4)
    with pytest.raises(ValueError, match='Unaligned'):
        _snapshot_elements([7, 9], 1, 1, metadata)
