import json
from pathlib import Path

import pytest

from core.performance_analysis.report import export_bottleneck_report

FIELDS = {'type', 'status', 'has_better_strategy', 'optimization_description', 'details_file'}


@pytest.mark.parametrize('status,gain,better', [
    ('below_improvement_threshold', .01, True), ('improvement_found', 2, True),
    ('no_improving_candidate', 0, False), ('budget_exceeded', None, None),
    ('unsafe_to_repartition', None, None),
])
def test_report_splits_details_and_distinguishes_unknown(tmp_path, status, gain, better):
    stage = dict(status=status, mir_module_index=0, current_max_to_mean_load=1.12, tasks=list(range(1000)))
    if gain is not None:
        stage.update(current_latency_us=10, candidate_latency_us=10-gain, improvement_us=gain)
    report = dict(status='completed', findings=[], analyses={'load_balance':dict(status='evaluated',stages=[stage])})
    before = json.dumps(report)
    summary = export_bottleneck_report(report, tmp_path)
    assert len(summary) == 1
    point = summary[0]
    assert set(point) == FIELDS
    assert point['type'] == 'load_balance'
    assert point['status'] == status
    assert point['has_better_strategy'] is better
    assert 'max_to_mean_load: 1.12' in point['optimization_description']
    detail = json.loads(Path(point['details_file']).read_text())
    assert detail['tasks'] == stage['tasks']
    assert detail['status'] == status
    assert detail['mir_module_index'] == 0
    assert 'stage' not in detail
    assert 'analyses' not in detail and 'stages' not in detail
    assert json.dumps(report) == before
    assert export_bottleneck_report(report, tmp_path)[0]['details_file'] != point['details_file']


def test_multiple_stages_and_unsupported_have_separate_files(tmp_path):
    stages = [dict(mir_module_index=0,status='budget_exceeded'),dict(mir_module_index=1,status='not_applicable')]
    report = dict(status='partial', unsupported_types=['missing'],
                  analyses={'load_balance':dict(status='evaluated',stages=stages)})
    points = export_bottleneck_report(report,tmp_path)
    assert [p['status'] for p in points] == ['budget_exceeded', 'not_applicable', 'unsupported']
    assert len({p['details_file'] for p in points}) == 3
    for i, point in enumerate(points[:2]):
        assert f'MIR module {i}:' in point['optimization_description']
        assert json.loads(Path(point['details_file']).read_text())['mir_module_index'] == i
    assert all(p['has_better_strategy'] is None for p in points)
    assert all(set(p) == FIELDS for p in points)


def test_details_prioritize_final_placement_without_changing_payload(tmp_path):
    stage = dict(tasks=[1,2], status='improvement_found', current_latency_us=10,
                 candidate_latency_us=9, improvement_us=1,
                 candidate_bindings={'task': {'aic_core_id': 1}}, subtask_order=['task'], mir_module_index=0)
    report = dict(analyses={'load_balance':dict(status='evaluated',stages=[stage])})
    before = json.dumps(report)
    point = export_bottleneck_report(report,tmp_path)[0]
    detail = json.loads(Path(point['details_file']).read_text())
    assert detail['candidate_bindings'] == stage['candidate_bindings']
    assert list(detail).index('candidate_bindings') < list(detail).index('tasks')
    assert json.dumps(report) == before


def test_legacy_findings_and_empty_results(tmp_path):
    report = dict(analyzed_types=['custom', 'empty'], findings=[
        dict(bottleneck_type='custom', suggestion='Optimize copy', locations=[dict(file='a.mlir',line=3)])])
    points = export_bottleneck_report(report,tmp_path)
    assert [p['type'] for p in points] == ['custom', 'empty']
    assert points[0]['optimization_description'] == 'Optimize copy'
    assert json.loads(Path(points[0]['details_file']).read_text())['locations'][0]['line'] == 3
    assert points[1]['status'] == 'no_bottleneck_detected'
    assert export_bottleneck_report({},tmp_path) == []


def test_partial_export_failure_removes_created_files(tmp_path):
    report = dict(analyses={'custom':dict(stages=[dict(status='completed'), dict(status='completed', bad=float('nan'))])})
    with pytest.raises(ValueError):
        export_bottleneck_report(report,tmp_path)
    assert list(tmp_path.iterdir()) == []
