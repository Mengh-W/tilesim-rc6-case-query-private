"""TTIR prediction support must not imply launch-wide placement support."""
import json
from pathlib import Path

import pytest

from core.performance_analysis.load_balance import analyzer
from core.performance_analysis.report import export_bottleneck_report
from tilesim.bottleneck_analysis import BottleneckContext, analyze_bottlenecks


@pytest.mark.parametrize('analysis_request', [None, {'bottleneck_types': ['load_balance']}])
@pytest.mark.parametrize('mir_inputs', [[], [object()]])
def test_ttir_returns_reason_without_measuring_or_searching(monkeypatch, tmp_path, analysis_request, mir_inputs):
    def forbidden(*args, **kwargs):
        raise AssertionError('Unsupported TTIR analysis must not replay or search')
    monkeypatch.setattr(analyzer, '_stage', forbidden)
    context = BottleneckContext(None, 'ttir', mir_inputs=mir_inputs)
    report = analyze_bottlenecks(context, analysis_request)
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
