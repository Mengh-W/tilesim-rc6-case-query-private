"""Replay conservative contiguous COPY merges on a private MIR copy.

Only adjacent, unmasked, statically contiguous 1-D copies between the same
storages are supported. No scatter/gather primitive or free packing is assumed.
"""
from copy import deepcopy
from dataclasses import replace
import math

from core.backend.evaluation.budget import EvaluationBudgetExceeded

from core.backend.evaluation import engine
from core.frontend.ir.mir.core import MirOp, TaskOp, ForOp, IfOp, WhileOp
from core.frontend.ir.mir.effects import Effect


def _copy_regions(op):
    if not isinstance(op, MirOp) or op.op != 'ts.copy' or op.scalar_effect is not None:
        return None
    # Other attributes may encode masking, strides, layout conversion or state.
    defaults = {'async': False, 'valid_shape': None, 'pipe_barrier_after': False,
                'pipeline_stage': None, 'workspace': None, 'workspace_slot': None,
                'pipeline_role': None, 'aiv_lane': None, 'gm_strides': None,
                'gm_allocation': None, 'gm_slot': None}
    if (any(k not in defaults or v != defaults[k] for k, v in op.attrs.items()) or
            len(op.inputs) != 1 or len(op.outputs) != 1 or len(op.effects) != 2):
        return None
    reads = [e.region for e in op.effects if e.reads and not e.writes]
    writes = [e.region for e in op.effects if e.writes and not e.reads]
    if len(reads) != 1 or len(writes) != 1:
        return None
    src, dst = reads[0], writes[0]
    if src.mem_loc == dst.mem_loc or src.dtype != dst.dtype or src.sizes != dst.sizes:
        return None
    for r in (src, dst):
        if (r.rank != 1 or set(r.attrs) - {'raw_shape', 'cache_slice_steps', 'cache_nested_slice'} or
                r.attrs.get('cache_nested_slice', False) or
                r.attrs.get('cache_slice_steps', [1]) != [1] or r.layout not in (None, 'ND') or
                any(type(v) is not int for v in r.offsets + r.sizes) or
                r.offsets[0] < 0 or r.sizes[0] <= 0):
            return None
        shape = r.attrs.get('raw_shape')
        if shape is not None and (len(shape) != 1 or type(shape[0]) is not int or
                                  r.offsets[0] + r.sizes[0] > shape[0]):
            return None
    # Existing storage regions are reused; no new buffer or capacity is needed.
    return src, dst


def _join(left, right):
    if (left.base != right.base or left.alias_set != right.alias_set or
            left.dtype != right.dtype or left.mem_loc != right.mem_loc or
            left.layout != right.layout or left.attrs != right.attrs or
            left.offsets[0] + left.sizes[0] != right.offsets[0]):
        return None
    return replace(left, sizes=(left.sizes[0] + right.sizes[0],))


def merged_program(module, records):
    """Return independent source-level merge plans; never mutate caller MIR."""
    locations = {(r['source'].get('file'), r['source'].get('line'),
                  r['source'].get('column')) for r in records if r.get('source')}
    plans = []

    def walk(body, path, start=0, stop=None):
        stop = len(body) if stop is None else stop
        i = start
        while i < stop:
            op = body[i]
            regions = _copy_regions(op)
            if regions and op.loc and (op.loc.file, op.loc.line, op.loc.column) in locations:
                src, dst = regions
                end = i + 1
                while end < stop and end - i < 16:
                    other = body[end]
                    pair = _copy_regions(other)
                    if not pair or not other.loc or (other.loc.file, other.loc.line, other.loc.column) not in locations:
                        break
                    joined_src, joined_dst = _join(src, pair[0]), _join(dst, pair[1])
                    if joined_src is None or joined_dst is None:
                        break
                    src, dst = joined_src, joined_dst
                    end += 1
                if end > i + 1:
                    plans.append((path, i, end, src, dst, [vars(n.loc) for n in body[i:end]]))
                    i = end
                    continue
            if isinstance(op, WhileOp):
                # The before region executes even on the final false condition.
                split = op.control.before_count
                walk(op.body, path + [(i, 'body')], 0, split)
                walk(op.body, path + [(i, 'body')], split)
            elif isinstance(op, (TaskOp, ForOp)):
                walk(op.body, path + [(i, 'body')])
            elif isinstance(op, IfOp):
                walk(op.then_body, path + [(i, 'then_body')])
                walk(op.else_body, path + [(i, 'else_body')])
            i += 1

    for index, func in enumerate(module.funcs):
        walk(func.body, [(index, 'func')])
    return plans


def apply_plans(module, plans):
    candidate = deepcopy(module)
    # Reverse traversal keeps sibling indices stable when replacing list slices.
    for path, start, end, src, dst, sources in reversed(plans):
        body = candidate.funcs[path[0][0]].body
        parent = None
        for index, field in path[1:]:
            parent = body[index]
            body = getattr(parent, field)
        if isinstance(parent, WhileOp):
            split = parent.control.before_count
            if start < split < end:
                raise ValueError('COPY merge crosses a while condition boundary')
            if end <= split:
                parent.control = replace(parent.control, before_count=split - (end - start - 1))
        merged = deepcopy(body[start])
        merged.effects = [Effect.read(src), Effect.write(dst)]
        body[start:end] = [merged]
    return candidate


def compare_candidate(item, request, baseline, report, max_evaluations=12):
    plans = merged_program(item.module, report.get('records', []))
    report['current_latency_us'] = baseline.latency
    report['comparison_scope'] = 'per_module_kernel_body; original buffers reused; launch overhead unchanged'
    report['candidate_solution'] = {
        'small_packet_locations': [dict(event_id=r['event_id'], subtask_id=r['subtask_id'],
            source=r.get('source'), transfers=r['transfers'], reads=r['reads'], writes=r['writes'])
            for r in report.get('records', [])],
        'merge_groups': [], 'selected_merge_group_ids': [],
        'unverified_batch_candidates': report.get('batch_candidates', []),
        'coverage': dict(truncated_events=report.get('truncated_events', 0),
                         dependency_budget_exceeded=report.get('dependency_budget_exceeded', False)),
    }
    solution = report['candidate_solution']
    for row in solution['small_packet_locations']:
        loc = row.get('source') or {}
        row['source_mapping'] = ('original_source' if loc.get('file') and type(loc.get('line')) is int
                                 else 'original_source_unavailable; event and storage regions identify the transfer')
    for ident, (_, _, _, src, dst, sources) in enumerate(plans):
        source_keys = {(s.get('file'), s.get('line'), s.get('column')) for s in sources}
        members = [r for r in report.get('records', []) if r.get('source') and
                   (r['source'].get('file'), r['source'].get('line'), r['source'].get('column')) in source_keys]
        solution['merge_groups'].append(dict(group_id=ident, sources=sources,
            event_ids=[r['event_id'] for r in members],
            original_copy_count=len(sources), merged_copy_count=1,
            action='Replace these adjacent COPY operations with one contiguous COPY per dynamic occurrence; preserve all consumers and synchronization.',
            merged_source=dict(storage=src.storage_key, memory=src.mem_loc.value, offsets=list(src.offsets), sizes=list(src.sizes)),
            merged_destination=dict(storage=dst.storage_key, memory=dst.mem_loc.value, offsets=list(dst.offsets), sizes=list(dst.sizes)),
            safety='Same source/destination allocations, contiguous 1-D intervals, identical dtype, no intervening operations, no extra buffer or packing.'))
    if not plans:
        solution['reason'] = ('No proven direct merge: only adjacent unmasked static 1-D COPY operations '
            'with contiguous regions in the same source and destination allocations can be replayed. '
            'Other batching candidates require layout/buffer/packing proof; no optimized latency is invented.')
        report['comparison_reason'] = solution['reason']
        return
    # Evaluate the combined plan, followed by individual plans if budget permits.
    choices = [list(range(len(plans)))]
    if len(plans) > 1:
        choices.extend([i] for i in range(len(plans)))
    evaluations = []
    failures = []
    stop_reason = 'candidates_exhausted'
    best, selected = baseline, []
    candidate_request = replace(request, options=replace(request.options, collect_small_packets=False))
    for ids in choices[:max_evaluations]:
        candidate_module = apply_plans(item.module, [plans[i] for i in ids])
        try:
            candidate = engine.evaluate(candidate_module, candidate_request)
            if not math.isfinite(candidate.latency) or candidate.latency < 0:
                raise ValueError('Invalid candidate latency')
        except EvaluationBudgetExceeded as exc:
            failures.append(dict(merge_group_ids=ids, status='budget_exceeded', reason=str(exc)))
            stop_reason = 'simulation_budget_exceeded'
            break
        except (ValueError, NotImplementedError) as exc:
            # Unsupported candidate geometry/model input must not erase baseline evidence.
            failures.append(dict(merge_group_ids=ids, status='candidate_failed', reason=str(exc)))
            continue
        evaluations.append(dict(merge_group_ids=ids, latency_us=candidate.latency))
        if candidate.latency < best.latency:
            best, selected = candidate, ids
    report['candidate_failures'] = failures
    report['search'] = dict(stop_reason=stop_reason, attempted_evaluations=len(evaluations) + len(failures),
                          successful_evaluations=len(evaluations), max_candidate_evaluations=max_evaluations)
    if not evaluations:
        status = 'budget_exceeded' if stop_reason == 'simulation_budget_exceeded' else 'candidates_failed'
        report.update(comparison_status=status, comparison_reason='No candidate completed validation; original transfers retained.',
                      candidate_evaluations=[])
        if report.get('status') != 'partial':
            report['status'] = status
        return
    gain = baseline.latency - best.latency
    report.update(candidate_latency_us=best.latency, improvement_us=gain,
                  improvement_ratio=gain / baseline.latency if baseline.latency else 0,
                  candidate_evaluations=evaluations, simulator_global_optimality_proven=False)
    solution['selected_merge_group_ids'] = selected
    solution['selection'] = 'Use only selected_merge_group_ids; other groups are evaluated alternatives, not recommendations.'
    report['comparison_status'] = ('improvement_found' if gain > max(1e-6, baseline.latency * .01)
        else 'below_improvement_threshold' if gain > 0 else 'no_improving_candidate')
    # Preserve partial coverage even when a safe local candidate was evaluated.
    if report.get('status') != 'partial':
        report['status'] = report['comparison_status']
