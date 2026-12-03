"""Extensible bottleneck diagnostics; production analyzers live under core.performance_analysis.

The wire format consists only of JSON values. A finding is advisory and never
modifies the operator, its IR, its scheduling policy or its simulation result.
"""
from copy import deepcopy
from dataclasses import dataclass, field
import json
from typing import Any, Callable

from core.pipeline.basic_operator import MirAnalysisInput
from core.performance_analysis.load_balance.analyzer import analyze_load_balance
from core.performance_analysis.small_packets import analyze_small_packets


def normalize_bottleneck_request(request=None):
    if request is None:
        request = {}
    if not isinstance(request, dict) or set(request) - {'bottleneck_types', 'options'}:
        raise ValueError('bottleneck_analysis must contain only bottleneck_types and options')
    types = request.get('bottleneck_types')
    if types is None:
        types = []
    if not isinstance(types, list) or any(not isinstance(t, str) or not t.strip() for t in types):
        raise ValueError('bottleneck_types must be a list of nonempty strings')
    if len(set(types)) != len(types):
        raise ValueError('bottleneck_types must not contain duplicates')
    options = request.get('options', {})
    if not isinstance(options, dict):
        raise ValueError('options must be a JSON object')
    # Round-trip ensures the public protocol contains JSON data, never Python objects.
    return json.loads(json.dumps(dict(bottleneck_types=types, options=options), allow_nan=False))


@dataclass
class BottleneckContext:
    """Backend-owned context, not serialized across the process boundary.

    source_path identifies original IR, not a temporary snapshot. For builtin DSL,
    operator exposes its DSL implementation; analyzers must obtain real locations
    from that implementation and omit locations when attribution is unavailable.
    """
    # Static analyzers may pass None and rely exclusively on mir_inputs.
    prediction: Any | None
    input_type: str
    source_path: str | None = None
    operator: Any = None
    input_metadata: dict = field(default_factory=dict)
    # Each module carries its own hardware configuration and symbol bindings.
    # Existing node locations are preserved; absent source locations must be omitted.
    mir_inputs: list[MirAnalysisInput] = field(default_factory=list)


def _validate_finding(finding, bottleneck_type):
    if not isinstance(finding, dict) or set(finding) - {'bottleneck_type', 'locations', 'suggestion'}:
        raise ValueError('invalid bottleneck finding fields')
    if finding.get('bottleneck_type') != bottleneck_type:
        raise ValueError('finding type must match its analyzer')
    suggestion = finding.get('suggestion')
    if not isinstance(suggestion, str) or not suggestion.strip():
        raise ValueError('finding requires a nonempty suggestion')
    locations = finding.get('locations', [])
    if not isinstance(locations, list):
        raise ValueError('locations must be a list')
    for location in locations:
        if not isinstance(location, dict) or set(location) - {'source_type', 'file', 'line', 'end_line'}:
            raise ValueError('invalid source location fields')
        if location.get('source_type') not in ('ttir', 'hivm_ir', 'dsl'):
            raise ValueError('invalid source_type')
        if not isinstance(location.get('file'), str) or not location['file'].strip():
            raise ValueError('source location requires a file identifier')
        line = location.get('line')
        end = location.get('end_line', line)
        if type(line) is not int or line < 1 or type(end) is not int or end < line:
            raise ValueError('source lines must be positive 1-based integers')
    return json.loads(json.dumps(dict(bottleneck_type=bottleneck_type,
                                     locations=locations, suggestion=suggestion), allow_nan=False))


class BottleneckAnalyzerRegistry:
    """Register at module initialization; each analyzer returns a list of findings.

    Legacy analyzers return a findings list. Structured analyzers return
    {findings: [...], details: {...}} and explicitly report unsupported/unsafe
    inputs in details. Errors propagate; an empty finding list alone must not
    be interpreted as a successful safety proof.
    """
    def __init__(self):
        self._analyzers: dict[str, Callable] = {}

    def register(self, bottleneck_type, analyzer):
        if not isinstance(bottleneck_type, str) or not bottleneck_type.strip() or not callable(analyzer):
            raise ValueError('analyzer requires a nonempty type and callable')
        if bottleneck_type in self._analyzers:
            raise ValueError('analyzer already registered: ' + bottleneck_type)
        self._analyzers[bottleneck_type] = analyzer

    def analyze(self, context, request=None):
        request = normalize_bottleneck_request(request)
        requested = request['bottleneck_types']
        selected = requested or list(self._analyzers)
        supported = [name for name in selected if name in self._analyzers]
        unsupported = [name for name in selected if name not in self._analyzers]
        findings = []
        analyses = {}
        for name in supported:
            result = self._analyzers[name](context, deepcopy(request['options']))
            if isinstance(result, dict):
                if set(result) != {'findings', 'details'} or not isinstance(result['details'], dict):
                    raise ValueError('analyzer report requires findings and details')
                analyses[name] = json.loads(json.dumps(result['details'], allow_nan=False))
                result = result['findings']
            if not isinstance(result, list):
                raise ValueError('analyzer must return a list of findings')
            findings.extend(_validate_finding(item, name) for item in result)
        status = ('partial' if supported else 'unsupported') if unsupported else (
            'completed' if supported else 'no_analyzers')
        return dict(status=status, requested_types=requested, analyzed_types=supported,
                    unsupported_types=unsupported, findings=findings, analyses=analyses)


bottleneck_analyzers = BottleneckAnalyzerRegistry()
bottleneck_analyzers.register('load_balance', analyze_load_balance)
bottleneck_analyzers.register('small_packets', analyze_small_packets)


def analyze_bottlenecks(context, request=None):
    """Run selected analyzers, or every registered analyzer when types are omitted."""
    return bottleneck_analyzers.analyze(context, request)
