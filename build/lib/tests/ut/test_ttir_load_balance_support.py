"""TTIR prediction support must not imply launch-wide placement support."""
import json
from pathlib import Path

import pytest

from core.backend.evaluation.request import EvaluationRequest
from core.frontend.ir.mir.core import FuncOp, Module
from core.performance_analysis.load_balance import analyzer
from core.performance_analysis.report import export_bottleneck_report
from core.pipeline.basic_operator import MirAnalysisInput
from tilesim.bottleneck_analysis import BottleneckContext, analyze_bottlenecks


@pytest.mark.parametrize('mir_inputs', [[], [object()]])
def test_ttir_returns_reason_without_measuring_or_searching(monkeypatch, tmp_path, mir_inputs):
    def forbidden(*args, **kwargs):
        raise AssertionError('Unsupported TTIR analysis must not replay or search')
    monkeypatch.setattr(analyzer, '_stage', forbidden)
    context = BottleneckContext(None, 'ttir', mir_inputs=mir_inputs)
    report = analyze_bottlenecks(context, {'bottleneck_types': ['load_balance']})
    assert report['findings'] == []
    assert report['analyses']['load_balance']['status'] == 'unsupported'
    points = export_bottleneck_report(report, tmp_path)
    assert len(points) == 1
    point = points[0]
    assert set(point) == {'type', 'status', 'has_better_strategy', 'optimization_description', 'details_file'}
    assert point['type'] == 'load_balance'
    assert point['status'] == 'unsupported'
    assert point['has_better_strategy'] is None
    assert 'TTIR' in point['optimization_description']
    assert 'launch grid' in point['optimization_description']
    assert 'max_to_mean_load' not in point['optimization_description']
    detail = json.loads(Path(point['details_file']).read_text())
    assert 'current_cores' not in detail
    assert 'candidate_bindings' not in detail
    assert detail['reason'] == point['optimization_description']


@pytest.mark.parametrize('retain_mir_input', [False, True])
def test_ttir_default_analysis_reports_each_analyzer(tmp_path, retain_mir_input):
    mir_inputs = []
    if retain_mir_input:
        request = EvaluationRequest()
        # A retained module without its evaluation request cannot be replayed.
        mir_inputs.append(MirAnalysisInput(
            module=Module([FuncOp('main')]), backend=request.backend,
            symbols=request.inputs.symbols, evaluation_request=None,
        ))
    context = BottleneckContext(None, 'ttir', mir_inputs=mir_inputs)
    report = analyze_bottlenecks(context)
    assert set(report['analyzed_types']) == {'load_balance', 'small_packets'}
    assert report['findings'] == []
    points = export_bottleneck_report(report, tmp_path)
    assert len(points) == 2
    by_type = {point['type']: point for point in points}
    assert set(by_type) == {'load_balance', 'small_packets'}
    assert by_type['load_balance']['status'] == 'unsupported'
    assert by_type['small_packets']['status'] == 'not_applicable'
    assert all(point['has_better_strategy'] is None for point in points)
