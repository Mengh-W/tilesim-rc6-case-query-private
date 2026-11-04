"""Measure current per-core work and validate a safe whole-task repartition."""
from dataclasses import replace
import math

from core.backend.evaluation.engine import evaluate
from core.backend.planning.core_mapping import CoreBinding
from core.backend.planning.execution_plan import PlacementPlan
from core.backend.planning.subtask_graph import SubTaskGraph
from core.frontend.ir.mir.core import TaskOp
from core.performance_analysis.load_balance.safety import (
    independent_accesses, UnsupportedSafety, SafetyBudgetExceeded, CrossTaskConflict,
)
from core.performance_analysis.load_balance.solver import partition
from core.performance_analysis.load_balance.search import search_placements


def _union_duration(intervals):
    end = float('-inf')
    total = 0.0
    for start, stop in sorted(intervals):
        total += max(0.0, stop - max(start, end))
        end = max(end, stop)
    return total


def _bindings(kind, backend):
    return [CoreBinding(cv_group=g, lane=lane if kind == 'AIV' else None)
            for g in range(backend.cv_group_num)
            for lane in range(backend.aiv_lanes_per_group if kind == 'AIV' else 1)]


def _report_binding(kind, binding, backend):
    """Expose zero-based core IDs in separate AIC/AIV namespaces."""
    if binding.physical_core is not None or binding.cv_group is None:
        return {}
    if kind == 'AIC':
        return {'aic_core_id': binding.cv_group}
    if kind == 'AIV' and binding.lane is not None:
        return {'aiv_core_id': binding.cv_group * backend.aiv_lanes_per_group + binding.lane}
    return {}


def _measure(graph, trace, backend):
    by_task = {t.id: [] for t in graph.subtasks}
    for row in trace:
        if row.get('subtask_id') in by_task:
            by_task[row['subtask_id']].append((row['start'], row['end']))
    tasks = []
    cores = {}
    for kind in sorted({t.core_type for t in graph.subtasks}):
        if kind in ('AIC', 'AIV'):
            for b in _bindings(kind, backend):
                cores[(kind, b.cv_group, b.lane, b.physical_core)] = []
    for task in graph.subtasks:
        intervals = by_task[task.id]
        key = (task.core_type, task.cv_group, task.lane, task.physical_core)
        cores.setdefault(key, []).extend(intervals)
        tasks.append(dict(task_id=task.id, index=list(task.index), core_type=task.core_type,
                          binding=_report_binding(task.core_type,
                              CoreBinding(task.cv_group, task.lane, task.physical_core), backend),
                          active_us=_union_duration(intervals)))
    rows = []
    for (kind, group, lane, physical), intervals in cores.items():
        active = _union_duration(intervals)
        end = max((b for _, b in intervals), default=0.0)
        rows.append(dict(core_type=kind,
                         **_report_binding(kind, CoreBinding(group, lane, physical), backend),
                         active_us=active, completion_us=end, idle_us=max(0.0, end-active)))
    return rows, tasks


def _stage(item, options):
    request = item.evaluation_request
    if request is None:
        return dict(status='not_applicable', reason='Concrete evaluation request was not retained')
    if len(item.module.funcs) != 1:
        return dict(status='not_applicable', reason='Expected one executable MIR function')
    count = sum(math.prod(item.symbols.require_int(v) for v in task.ranges)
                for task in item.module.funcs[0].body if isinstance(task, TaskOp))
    if count > options['max_tasks']:
        return dict(status='not_applicable', reason='Task count exceeds analysis budget', task_count=count)
    # Full replay is analysis-only, including when the original prediction used fast mode.
    request = replace(request, options=replace(request.options, retain_trace=True,
        fast_mode=False, critical_core_only=False, subtask_profile_cache=False))
    baseline = evaluate(item.module, request)
    backend = request.backend
    graph = SubTaskGraph.from_func(item.module.funcs[0], backend.cv_group_num,
        backend.aiv_lanes_per_group, placement_bindings=request.execution.placement.bindings,
        symbols=request.inputs.symbols)
    cores, tasks = _measure(graph, baseline.trace, backend)
    for core in cores:
        core['idle_us'] = max(0.0, baseline.latency - core['active_us'])
    mean = sum(c['active_us'] for c in cores) / len(cores) if cores else 0.0
    report = dict(status='not_applicable', current_latency_us=baseline.latency,
                  current_max_to_mean_load=max((c['active_us'] for c in cores), default=0.0)/mean if mean else 0.0,
                  current_cores=cores, tasks=tasks,
                  measurement='union_of_event_active_intervals_us; overlapping pipelines counted once')
    if not graph.subtasks:
        report['reason'] = 'No expanded subtasks'
        return report
    if len(graph.subtasks) > options['max_tasks']:
        report['reason'] = 'Task count exceeds analysis budget'
        return report
    stats = {}
    report['safety_check'] = stats
    try:
        proof = independent_accesses(graph, item.symbols,
                                    max_operations=options['max_safety_operations'], stats=stats)
    except SafetyBudgetExceeded as exc:
        report.update(status='budget_exceeded', reason=str(exc))
        return report
    except CrossTaskConflict as exc:
        report.update(status='unsafe_to_repartition', reason=str(exc))
        return report
    except UnsupportedSafety as exc:
        report.update(status='not_applicable', reason=str(exc))
        return report
    kind = graph.subtasks[0].core_type
    if any(t.core_type != kind for t in graph.subtasks):
        report['reason'] = 'Heterogeneous task types require joint scheduling'
        return report
    bindings = _bindings(kind, backend)
    weights = [t['active_us'] for t in tasks]
    solution = partition(weights, len(bindings), max_nodes=options['max_search_nodes'])
    original_bindings = [CoreBinding(t.cv_group, t.lane, t.physical_core) for t in graph.subtasks]
    if any(binding not in bindings for binding in original_bindings):
        report['reason'] = 'Noncanonical physical bindings require a dedicated search space'
        return report
    original = [bindings.index(binding) for binding in original_bindings]

    def replay(assignment):
        placement = {task.id: bindings[core] for task, core in zip(graph.subtasks, assignment)}
        # Preserve issue order and every intra-task operation; only placement changes.
        plan = replace(request.execution, placement=PlacementPlan(placement))
        return evaluate(item.module, replace(request, execution=plan))

    assignment, candidate, search = search_placements(
        original, solution['assignment'], weights, len(bindings), replay, baseline,
        max_evaluations=options['max_candidate_evaluations'])
    placement = {task.id: bindings[core] for task, core in zip(graph.subtasks, assignment)}
    solution['role'] = 'additive_model_seed_not_final_simulator_selection'
    candidate_graph = SubTaskGraph.from_func(item.module.funcs[0], backend.cv_group_num,
        backend.aiv_lanes_per_group, placement_bindings=placement, symbols=request.inputs.symbols)
    candidate_cores, _ = _measure(candidate_graph, candidate.trace, backend)
    for core in candidate_cores:
        core['idle_us'] = max(0.0, candidate.latency - core['active_us'])
    improvement = baseline.latency - candidate.latency
    tolerance = max(options['min_improvement_us'], baseline.latency * options['min_improvement_ratio'])
    improved = improvement > tolerance
    report.update(status=('improvement_found' if improved else
                          'below_improvement_threshold' if improvement > 0 else 'no_improving_candidate'),
        candidate_latency_us=candidate.latency, candidate_cores=candidate_cores,
        improvement_us=improvement, improvement_ratio=improvement / baseline.latency if baseline.latency else 0,
        solver=solution, search=search, safety_proof=proof,
        precision_scope='TS-MIR storage/alias contract; entire tasks relocated without changing arithmetic order',
        candidate_bindings={key: _report_binding(kind, value, backend) for key, value in placement.items()},
        subtask_order=list(request.execution.ordering.subtask_order),
        simulator_global_optimality_proven=False)
    return report


def analyze_load_balance(context, options):
    config = dict(max_tasks=256, max_search_nodes=100000, max_safety_operations=100000,
                  max_candidate_evaluations=12,
                  min_improvement_us=1e-6, min_improvement_ratio=0.01)
    supplied = options.get('load_balance', {})
    if not isinstance(supplied, dict) or set(supplied) - set(config):
        raise ValueError('Invalid load_balance options')
    config.update(supplied)
    for key in ('max_tasks', 'max_search_nodes', 'max_safety_operations', 'max_candidate_evaluations'):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(key + ' must be a positive integer')
    for key in ('min_improvement_us', 'min_improvement_ratio'):
        if type(config[key]) not in (int, float) or not math.isfinite(config[key]) or config[key] < 0:
            raise ValueError(key + ' must be finite and nonnegative')
    stages = []
    findings = []
    for index, item in enumerate(context.mir_inputs):
        report = _stage(item, config)
        report['mir_module_index'] = index
        stages.append(report)
        if report['status'] == 'improvement_found':
            findings.append(dict(bottleneck_type='load_balance', locations=[], suggestion=(
                f"MIR module {index}: relocate whole independent subtasks using "
                f"analyses.load_balance.stages[{index}].candidate_bindings; preserve subtask_order "
                f"and each task's arithmetic order. Simulated kernel-body time changes from "
                f"{report['current_latency_us']:.6g} us to {report['candidate_latency_us']:.6g} us. "
                "This is the best evaluated candidate within the search budget, not a proven global optimum. "
                "Validate the emitted implementation against the original numerical results before deployment.")))
    return dict(findings=findings, details=dict(
        status='evaluated' if stages else 'not_applicable', stages=stages,
        reason=None if stages else 'No TS-MIR analysis inputs',
        scope='per_module_kernel_body; launch overhead unchanged; no automatic code rewriting'))
