"""Compare real baseline/candidate simulations and reject unsafe merge geometry."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import tilesim as ts

from core.common.entity import DType, MemLoc
from core.frontend.ir.mir.core import Module, FuncOp, TaskOp, MirOp, Value, SourceLoc
from core.frontend.ir.mir.effects import TensorRegion, Effect
from core.backend.evaluation.engine import evaluate
from core.backend.evaluation.request import EvalOptions, EvaluationRequest
from core.backend.planning.execution_plan import ExecutionPlan, PlacementPlan, OrderingPlan
from core.backend.planning.core_mapping import CoreBinding
from core.performance_analysis.small_packets_replay import merged_program, apply_plans, compare_candidate
from core.performance_analysis.small_packets import analyze_small_packets
from core.performance_analysis.report import export_bottleneck_report


def program(second_offset=8, second_base='input', attrs=None):
    copies = []
    for index, offset in enumerate((0, second_offset)):
        src = TensorRegion('input' if index == 0 else second_base, (offset,), (8,), MemLoc.GM, DType.FP32)
        dst = TensorRegion('buffer', (offset,), (8,), MemLoc.UB, DType.FP32)
        copies.append(MirOp('ts.copy', inputs=[Value(src.base)], outputs=[Value(dst.base)],
            effects=[Effect.read(src), Effect.write(dst)], attrs=attrs or {},
            loc=SourceLoc('original.mlir', index + 1, 1)))
    return Module([FuncOp('main', body=[TaskOp('copy', [], [], body=copies, attrs={'core_type': 'AIV'})])])


def context(module, *, collect_small_packets=False):
    request = EvaluationRequest(options=EvalOptions(collect_small_packets=collect_small_packets),
        execution=ExecutionPlan(
        placement=PlacementPlan({'copy()': CoreBinding(cv_group=0, lane=0)}),
        ordering=OrderingPlan(('copy()',))))
    return SimpleNamespace(mir_inputs=[SimpleNamespace(module=module, evaluation_request=request)],
                           prediction=None, input_type='ttir', source_path='original.mlir')


def test_real_merge_replay_and_export_order(tmp_path):
    module = program()
    original = deepcopy(module)
    result = analyze_small_packets(context(module), {})
    stage = result['details']['stages'][0]
    assert module == original
    assert stage['candidate_evaluations']
    assert stage['candidate_latency_us'] <= stage['current_latency_us']
    assert stage['improvement_us'] == pytest.approx(stage['current_latency_us'] - stage['candidate_latency_us'])
    solution = stage['candidate_solution']
    group = solution['merge_groups'][0]
    assert group['original_copy_count'] == 2 and group['merged_copy_count'] == 1
    assert group['merged_source']['sizes'] == [16]
    assert group['event_ids'] == [0, 1]
    assert [s['line'] for s in group['sources']] == [1, 2]
    plans = merged_program(module, stage['records'])
    candidate = evaluate(apply_plans(module, plans), context(module).mir_inputs[0].evaluation_request)
    assert candidate.latency == pytest.approx(stage['candidate_evaluations'][0]['latency_us'])
    baseline = evaluate(module, context(module).mir_inputs[0].evaluation_request)
    assert candidate.data_transfer == baseline.data_transfer
    report = {'analyses': {'small_packets': result['details']}}
    point = export_bottleneck_report(report, tmp_path)[0]
    assert point['has_better_strategy'] == (stage['improvement_us'] > 0)
    assert 'Kernel-body latency:' in point['optimization_description']
    assert 'improvement:' in point['optimization_description']
    detail = json.loads(Path(point['details_file']).read_text(encoding='utf-8'))
    keys = list(detail)
    assert keys[keys.index('optimization_description') + 1] == 'candidate_solution'


@pytest.mark.parametrize('kwargs', [dict(second_offset=4), dict(second_offset=16),
    dict(second_base='other_allocation'), dict(attrs={'valid_shape': (8,)})])
def test_unproven_layout_is_not_replayed(kwargs):
    result = analyze_small_packets(context(program(**kwargs)), {})
    stage = result['details']['stages'][0]
    assert not stage['candidate_solution']['merge_groups']
    assert 'candidate_latency_us' not in stage
    assert stage['comparison_reason']


def test_intervening_consumer_prevents_merge():
    module = program()
    body = module.funcs[0].body[0].body
    body.insert(1, MirOp('ts.barrier'))
    records = [{'source': vars(op.loc)} for op in body if op.loc]
    assert not merged_program(module, records)


def test_partial_remains_partial_with_measured_comparison(tmp_path):
    # Exercise coverage status independently from measured strategy status.
    detail = dict(status='partial', current_latency_us=10., candidate_latency_us=8.,
                  improvement_us=2., improvement_ratio=.2, comparison_status='improvement_found')
    point = export_bottleneck_report({'analyses': {'small_packets': {'stages': [detail]}}}, tmp_path)[0]
    assert point['status'] == 'partial' and point['has_better_strategy'] is True


def test_invalid_budget():
    with pytest.raises(ValueError, match='positive integer'):
        analyze_small_packets(context(program()), {'small_packets': {'max_candidate_evaluations': False}})


def test_slower_candidate_keeps_original_and_reports_false(monkeypatch, tmp_path):
    module = program()
    request = context(module, collect_small_packets=True).mir_inputs[0].evaluation_request
    baseline = evaluate(module, request)
    report = deepcopy(baseline.tuning_result['small_packets'])
    monkeypatch.setattr('core.backend.evaluation.engine.evaluate',
                        lambda *args: SimpleNamespace(latency=baseline.latency * 2))
    compare_candidate(SimpleNamespace(module=module), request, baseline, report)
    assert report['candidate_solution']['selected_merge_group_ids'] == []
    assert report['candidate_latency_us'] == baseline.latency
    assert report['candidate_evaluations'][0]['latency_us'] == baseline.latency * 2
    point = export_bottleneck_report({'analyses': {'small_packets': {'stages': [report]}}}, tmp_path)[0]
    assert point['has_better_strategy'] is False
    assert 'improvement: 0 us' in point['optimization_description']


@pytest.mark.parametrize('factor,status', [(.5, 'improvement_found'), (.995, 'below_improvement_threshold')])
def test_positive_gain_matches_load_balance_semantics(monkeypatch, tmp_path, factor, status):
    module = program()
    request = context(module, collect_small_packets=True).mir_inputs[0].evaluation_request
    baseline = evaluate(module, request)
    report = deepcopy(baseline.tuning_result['small_packets'])
    monkeypatch.setattr('core.backend.evaluation.engine.evaluate',
                        lambda *args: SimpleNamespace(latency=baseline.latency * factor))
    compare_candidate(SimpleNamespace(module=module), request, baseline, report)
    assert report['comparison_status'] == status
    assert report['candidate_solution']['selected_merge_group_ids'] == [0]
    assert report['improvement_ratio'] == pytest.approx(1 - factor)
    point = export_bottleneck_report({'analyses': {'small_packets': {'stages': [report]}}}, tmp_path)[0]
    assert point['has_better_strategy'] is True
    assert f'({1-factor:.2%})' in point['optimization_description']


@ts.T.prim_func
def contiguous_copy(A: ts.T.Tensor((16,), 'float32'), B: ts.T.Tensor((16,), 'float32')):
    with ts.T.task('copy', grid=(1,), core_type='AIV') as i:
        tmp = ts.T.alloc.ub((16,), 'float32')
        ts.T.copy(A[0:8], tmp[0:8])
        ts.T.copy(A[8:16], tmp[8:16])
        ts.T.copy(tmp, B)


def test_real_dsl_frontend_copy_metadata_is_supported(tmp_path):
    result = ts.predict_operator(contiguous_copy, target=ts.BuiltinHardwareTarget(ts.ArchName.N910B1),
        bottleneck_analysis={'bottleneck_types': ['small_packets']}, bottleneck_output_dir=tmp_path)
    point = result.bottleneck_analysis[0]
    detail = json.loads(Path(point['details_file']).read_text(encoding='utf-8'))
    assert detail['candidate_solution']['merge_groups']
    assert detail['candidate_evaluations']
    assert isinstance(point['has_better_strategy'], bool)
