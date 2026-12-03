"""Export one compact entry and one detail artifact per analysis point."""
import json
from pathlib import Path
import tempfile


def _load_balance_stage(stage):
    compared = 'candidate_latency_us' in stage
    better = stage.get('improvement_us', 0) > 0 if compared else None
    if better:
        description = (
            'Relocate whole independent tasks according to candidate_bindings in the details file; '
            "preserve subtask_order and each task's arithmetic order. "
            f"Kernel-body latency: {stage['current_latency_us']:.6g} -> "
            f"{stage['candidate_latency_us']:.6g} us. "
            'This is the best evaluated plan, not a proven global optimum.'
        )
        if stage['status'] == 'below_improvement_threshold':
            description += ' Improvement is below the configured recommendation threshold.'
    elif compared:
        description = 'Keep the original placement; no faster plan was found within the search budget.'
    else:
        description = stage.get('reason') or 'Analysis did not complete; no placement recommendation is available.'
    ratio = stage.get('current_max_to_mean_load')
    if ratio is not None:
        label = 'AIC matrix-work' if stage.get('analysis_method') == 'hivm_aic_matrix_workload' else 'Current'
        description = f'{label} max_to_mean_load: {ratio:.6g}. ' + description
    if 'mir_module_index' in stage:
        description = f"MIR module {stage['mir_module_index']}: " + description
    return better, description


def _small_packets_stage(stage):
    """Use the same measured-improvement semantics as load balance."""
    if stage.get("reason"):
        return None, stage["reason"]
    count = stage.get("small_packet_event_count", len(stage.get("records", [])))
    candidates = stage.get("batch_candidate_count", len(stage.get("batch_candidates", [])))
    compared = 'candidate_latency_us' in stage
    better = stage.get('improvement_us', 0) > 0 if compared else None
    if compared:
        comparison = (
            f"Kernel-body latency: {stage['current_latency_us']:.6g} -> "
            f"{stage['candidate_latency_us']:.6g} us; "
            f"improvement: {stage.get('improvement_us', 0):.6g} us "
            f"({stage.get('improvement_ratio', 0):.2%}). "
            + ('Apply the selected contiguous COPY merges in candidate_solution. ' if better else
               'Keep the original transfers; no faster plan was found within the search budget. ')
            + 'This is the best evaluated plan, not a proven global optimum. '
        )
        if stage.get('comparison_status') == 'below_improvement_threshold':
            comparison += 'Improvement is below the configured recommendation threshold. '
    else:
        current = stage.get('current_latency_us')
        comparison = (f'Current kernel-body latency: {current:.6g} us; ' if current is not None else '')
        comparison += 'Optimized latency and performance gain are unavailable: ' + stage.get(
            'comparison_reason', 'No replayable candidate was evaluated.') + ' '
    description = comparison + (
        f"Detected {count} small-packet events (<90% reference bandwidth); "
        f"{candidates} independent batching candidates. "
        "See records, optimization_hints and annotated_ir in the details file. "
        "Disjoint writes and no data/synchronization dependencies are required; "
        "overlapping reads are allowed. Validate physical layout, buffer capacity "
        "and packing cost for unverified candidates before batching."
    )
    if "mir_module_index" in stage:
        description = f"MIR module {stage['mir_module_index']}: " + description
    return better, description


def _analysis_points(report):
    """Flatten stages; keep legacy findings and unsupported requests visible."""
    structured = report.get('analyses', {})
    for name, details in structured.items():
        stages = details.get('stages')
        if stages:
            for index, stage in enumerate(stages):
                yield name, {**{key: value for key, value in details.items() if key not in ('stages', 'status')},
                             **stage, 'mir_module_index': stage.get('mir_module_index', index)}
        else:
            yield name, {key: value for key, value in details.items() if key != 'stages'}
    for finding in report.get('findings', []):
        name = finding['bottleneck_type']
        if name not in structured:
            yield name, dict(status='bottleneck_detected', locations=finding.get('locations', []),
                             optimization_description=finding['suggestion'])
    for name in report.get('analyzed_types', []):
        if name not in structured and not any(f['bottleneck_type'] == name for f in report.get('findings', [])):
            yield name, dict(status='no_bottleneck_detected', has_better_strategy=False)
    for name in report.get('unsupported_types', []):
        yield name, dict(status='unsupported', reason='Requested analyzer is not supported.')


def export_bottleneck_report(report, output_dir):
    """Return five-field entries, with one self-contained detail JSON per point.

    Stage outcomes replace dispatch-level completed/evaluated wrappers. The raw
    in-memory analyzer protocol remains unchanged. The caller owns file retention.
    """
    directory = Path(output_dir).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    entries, created = [], []
    try:
        for name, point in _analysis_points(report):
            status = point.get('status', 'unknown')
            if name == 'load_balance':
                better, description = _load_balance_stage(point)
            elif name == 'small_packets':
                better, description = _small_packets_stage(point)
            else:
                better = point.get('has_better_strategy')
                description = point.get('optimization_description') or point.get('reason') or 'No optimization recommendation is available.'
            summary = dict(type=name, status=status, has_better_strategy=better,
                           optimization_description=description)
            # Keep the actionable mapping ahead of verbose task/load/search data.
            priority = ('mir_module_index', 'candidate_bindings', 'subtask_order', 'current_latency_us',
                        'candidate_latency_us', 'improvement_us', 'improvement_ratio')
            solution = ({'candidate_solution': point.get('candidate_solution', {
                'small_packet_locations': [], 'merge_groups': [], 'selected_merge_group_ids': [],
                'reason': point.get('reason', 'No retained execution context for candidate replay.')} )}
                if name == 'small_packets' else {})
            detail = {**summary, **solution, **{key: point[key] for key in priority if key in point},
                      **{key: value for key, value in point.items() if key not in summary and key not in solution}}
            encoded = json.dumps(detail, ensure_ascii=False, allow_nan=False, indent=2)
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', prefix='bottleneck-',
                                             suffix='.json', dir=directory, delete=False) as stream:
                path = Path(stream.name)
                created.append(path)
                stream.write(encoded)
            entries.append(dict(**summary, details_file=str(path)))
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        raise
    return entries
