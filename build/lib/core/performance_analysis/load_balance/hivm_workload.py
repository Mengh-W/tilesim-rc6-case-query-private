"""HiVM AIC matrix work accounting without event scheduling or cost models.

Counts executed matrix shapes, not latency. Scalar/control metadata and MIX
signals are interpreted; tensor arithmetic and data movement are not simulated.
No task independence or numerical equivalence claim is made.
"""
from collections import Counter
from dataclasses import replace
import time
import json

from core.backend.evaluation.budget import ExecutionBudget, EvaluationBudgetExceeded
from core.backend.evaluation.semantic_execution import SemanticExecution
from core.backend.evaluation.l2_stream import _slice_live_scalars
from core.backend.planning.subtask_graph import SubTaskGraph
from core.common.entity import CoreUnit
from core.frontend.ir.mir.core import ForOp, IfOp, MirOp, WhileOp
from core.frontend.ir.mir.op_defs import BUILTIN_OP_DEFS
from core.performance_analysis.load_balance.workload_search import search_workload


_MATRIX_OPS = {'ts.gemm', 'ts.mmad'}
_BLOCK_SYNC = {'hivm.hir.sync_block_set', 'hivm.hir.sync_block_wait'}


def _cube_op(op):
    definition = BUILTIN_OP_DEFS.get(op.op)
    return op.op in _MATRIX_OPS or (definition is not None and CoreUnit.CUBE in definition.core_units)


def _work_slice(nodes):
    """Keep control semantics and cube operations, excluding tensor execution.

    Unsupported cube operations remain visible and cause an explicit rejection
    when executed. Scalar def-use pruning runs only after this conservative slice.
    """
    result = []
    for node in nodes:
        if isinstance(node, MirOp):
            if (_cube_op(node) or node.scalar_effect is not None or
                    node.attrs.get('hivm_ssbuffer') or node.attrs.get('_workload_boundary') or
                    node.attrs.get('sync_type') in _BLOCK_SYNC):
                result.append(node)
        elif isinstance(node, WhileOp):
            split = node.control.before_count
            before = _work_slice(node.body[:split])
            after = _work_slice(node.body[split:])
            result.append(replace(node, body=before + after,
                                  control=replace(node.control, before_count=len(before))))
        elif isinstance(node, ForOp):
            result.append(replace(node, body=_work_slice(node.body)))
        elif isinstance(node, IfOp):
            result.append(replace(node, then_body=_work_slice(node.then_body),
                                  else_body=_work_slice(node.else_body)))
        else:
            raise ValueError('Unsupported HiVM workload control node: ' + type(node).__name__)
    return result


def _mark_units(nodes, index_name, identity=None, scope=()):
    """Instrument an explicitly selected loop, without modifying source MIR.

    The selection is a user-supplied grouping assumption, not a safety proof.
    Mark zero-work iterations as well as iterations containing matrix operations.
    """
    marked, matches = [], 0
    for node in nodes:
        if isinstance(node, ForOp):
            if node.index.name == index_name:
                if isinstance(node, WhileOp):
                    raise ValueError('A counted for-loop is required for workload task grouping')
                if identity is not None and set(identity) - (set(scope) | {index_name}):
                    raise ValueError('workload_task_identity requires launch or enclosing counted-loop indices')
                begin = MirOp('ts.scalar_aic',attrs={'_workload_boundary':'begin','index':index_name})
                end = MirOp('ts.scalar_aic',attrs={'_workload_boundary':'end','index':index_name})
                node = replace(node, body=[begin,*node.body,end])
                matches += 1
            else:
                body, found = _mark_units(node.body, index_name, identity,
                    scope + (() if isinstance(node, WhileOp) else (node.index.name,)))
                node = replace(node,body=body)
                matches += found
        elif isinstance(node, IfOp):
            left,nl = _mark_units(node.then_body, index_name, identity, scope)
            right,nr = _mark_units(node.else_body, index_name, identity, scope)
            node = replace(node,then_body=left,else_body=right)
            matches += nl+nr
        marked.append(node)
    return marked,matches


def _matrix_feature(runner, task, op, env):
    """Bind actual matrix extents; never use a missing shape's default value."""
    if op.op not in _MATRIX_OPS:
        raise ValueError('Unsupported AIC matrix operation: ' + op.op)
    if task.core_type != 'AIC':
        raise ValueError('Matrix operation outside an AIC task')
    names = BUILTIN_OP_DEFS[op.op].inputs
    operands = dict(zip(names, op.inputs))

    def integer(expr):
        value = runner.evaluate_dimension(expr, task, env)
        if type(value) is not int or value < 0:
            raise ValueError('Unresolved or negative matrix dimension: ' + str(expr))
        return value

    def shape(value):
        if value is None:
            raise ValueError('Missing matrix operand')
        dims = value.attrs.get('region', {}).get('sizes') or value.attrs.get('shape')
        if dims is None or len(dims) != 2:
            raise ValueError('HiVM AIC workload requires explicit rank-2 matrix extents')
        return tuple(integer(d) for d in dims)

    a, b = operands.get('a'), operands.get('b')
    m, k = shape(a)
    kb, n = shape(b)
    ta = runner.evaluate_condition(op.attrs.get('transpose_a', False), task, env)
    tb = runner.evaluate_condition(op.attrs.get('transpose_b', False), task, env)
    if ta:
        m, k = k, m
    if tb:
        kb, n = n, kb
    if k != kb or len(op.outputs) != 1 or shape(op.outputs[0]) != (m, n):
        raise ValueError('Inconsistent matrix extents in ' + op.op)
    # 2MNK counts scalar multiply/add operations for both floating and integer
    # inputs. It is not a throughput-weighted estimate across different dtypes.
    return (op.op, m, n, k, str(a.attrs.get('dtype')), str(b.attrs.get('dtype')), bool(ta), bool(tb))


def analyze_hivm_workload(item, options):
    """Accumulate full-launch per-AIC work with bounded semantic execution."""
    start = time.monotonic()
    budget = ExecutionBudget(options['max_workload_steps'], options['max_workload_seconds'])
    try:
        graph = SubTaskGraph.from_func(item.module.funcs[0], item.backend.cv_group_num,
            item.backend.aiv_lanes_per_group,
            placement_bindings=item.evaluation_request.execution.placement.bindings, symbols=item.symbols)
        if graph.channels or any(graph.dependencies.values()):
            raise ValueError('Task channels are not supported by HiVM workload accounting')
        if not any(t.core_type == 'AIC' for t in graph.subtasks):
            raise ValueError('No AIC tasks in this HiVM launch')
        index_name = options.get('workload_task_index')
        identity = options.get('workload_task_identity')
        units, active_units = {}, {}
        cache = {}
        for task in graph.subtasks:
            # Multiple blocks share one body; slice it once without mutating MIR.
            key = (id(task.body),task.core_type)
            if key not in cache:
                body = task.body
                if index_name is not None and task.core_type == 'AIC':
                    body, matches = _mark_units(body, index_name, identity, tuple(task.index_env))
                    if matches != 1:
                        raise ValueError('workload_task_index must select exactly one loop in each AIC template')
                cache[key] = _slice_live_scalars(_work_slice(body))
            task.body = cache[key]
        if any(t.core_type not in ('AIC', 'AIV') for t in graph.subtasks):
            raise ValueError('Unsupported HiVM core type')
        runner = SemanticExecution(cv_group_num=item.backend.cv_group_num,
            aiv_lanes_per_group=item.backend.aiv_lanes_per_group, symbols=item.symbols,
            execution_plan=item.evaluation_request.execution, checkpoint=budget.step)
        operations = runner.iter_operations(graph, item.evaluation_request.execution)
        counts = {core: Counter() for core in range(item.backend.cv_group_num)}
        feature_ids, features, work_cache = {}, [], {}
        total = 0
        for task, op, env in operations:
            boundary = op.attrs.get('_workload_boundary')
            if boundary:
                if boundary == 'end':
                    active_units.pop(task.id,None)
                else:
                    index = env.get(index_name)
                    if type(index) is not int:
                        raise ValueError('Logical workload task index must be a concrete integer')
                    coordinates = None
                    if identity is not None:
                        # Launch indices describe the original logical execution, not
                        # the physical destination selected by the repartition search.
                        coordinates = {name: env.get(name, task.index_env.get(name)) for name in identity}
                        if any(type(value) is not int for value in coordinates.values()):
                            raise ValueError('Logical workload identity coordinates must be concrete integers')
                        key = json.dumps([task.task_name, list(coordinates.items())], separators=(',', ':'))
                    else:
                        key = f'{task.task_name}:{index}'
                    if key in units or task.id in active_units:
                        raise ValueError('Logical workload task identities must be unique and non-nested')
                    if len(units) >= options.get('max_workload_tasks',4096):
                        raise EvaluationBudgetExceeded('Logical workload task count exceeds budget')
                    units[key] = dict(task_id=key,logical_index=index,aic_core_id=task.cv_group,
                                      matrix_scalar_ops=0,matrix_instruction_count=0)
                    if coordinates is not None:
                        units[key]['logical_coordinates'] = coordinates
                    active_units[task.id] = key
                continue
            if not _cube_op(op):
                continue
            feature = _matrix_feature(runner, task, op, env)
            if task.cv_group not in counts:
                raise ValueError('AIC workload requires a concrete valid physical core binding')
            if feature not in feature_ids:
                index = feature_ids[feature] = len(features)
                name, m, n, k, da, db, ta, tb = feature
                work_cache[index] = 2 * m * n * k
                features.append(dict(feature_id=index, operation=name, m=m, n=n, k=k,
                    dtype_a=da, dtype_b=db, transpose_a=ta, transpose_b=tb,
                    scalar_ops_per_instruction=work_cache[index]))
            if index_name is not None:
                key = active_units.get(task.id)
                if key is None:
                    raise ValueError('Matrix computation outside the selected logical task loop')
                units[key]['matrix_scalar_ops'] += work_cache[feature_ids[feature]]
                units[key]['matrix_instruction_count'] += 1
            counts[task.cv_group][feature_ids[feature]] += 1
            total += 1
        budget.check_time()
        if not total:
            raise ValueError('No executed AIC GEMM/MMAD operations')
        cores = [dict(aic_core_id=core, matrix_instruction_count=sum(values.values()),
                      matrix_scalar_ops=sum(work_cache[k] * v for k, v in values.items()),
                      feature_counts={str(k): v for k, v in sorted(values.items())})
                 for core, values in counts.items()]
        mean = sum(row['matrix_scalar_ops'] for row in cores) / len(cores)
        ratio = max(row['matrix_scalar_ops'] for row in cores) / mean if mean else 0.0
        report = dict(status='estimated_only', analysis_method='hivm_aic_matrix_workload',
            measurement_scope='full_launch_aic_matrix_work', scope='AIC matrix work only; no latency or repartition proof', work_unit='scalar_multiply_add_ops',
            workload_model='sum(2*M*N*K) over actually executed GEMM/MMAD',
            current_max_to_mean_load=ratio, current_cores=cores,
            workload_imbalanced=ratio > 1.0 + options['min_improvement_ratio'],
            imbalance_ratio_threshold=1.0 + options['min_improvement_ratio'],
            matrix_features=features, matrix_instruction_count=total,
            workload_cache=dict(scope='single_analysis_request', unique_features=len(features),
                                hits=total-len(features), sliced_templates=len(cache)),
            analysis_seconds=time.monotonic()-start, semantic_steps=budget.steps,
            task_count=len(graph.subtasks), event_simulations=0,
            reason=('AIC matrix work was counted for the full launch; this is not a latency prediction. '
                    'AIV computation, transfers, waits and contention are excluded. '
                    'No repartition is recommended because movable logical task boundaries and independence are not proven.'),
            safety_check=dict(status='not_checked', scope='no_candidate_generated'))
        if index_name is not None:
            ordered = sorted(units.values(), key=lambda t: (
                tuple(t['logical_coordinates'].values()) if identity is not None else (t['logical_index'],),
                t['task_id']))
            search = search_workload(ordered,item.backend.cv_group_num,
                max_rounds=options.get('max_surrogate_rounds',16),
                max_neighbors=options.get('max_workload_neighbors',100000))
            report['workload_search'] = search
            report['logical_task_index'] = index_name
            if identity is not None:
                report['logical_task_identity'] = list(identity)
            report['safety_check'] = dict(status='not_checked',scope='experimental_workload_repartition')
            report['reason'] = (
                f"Experimental original/LPT move-swap search: maximum AIC matrix work "
                f"{search['current_max_matrix_scalar_ops']} -> {search['candidate_max_matrix_scalar_ops']} "
                f"scalar operations (estimated reduction {search['estimated_improvement_ratio']:.2%}). "
                'See workload_search.candidate_task_assignment for the logical-task mapping. '
                'This is not a latency prediction; safety, numerical correctness and performance are unverified.')
        report['analysis_seconds'] = time.monotonic()-start
        return report
    except (EvaluationBudgetExceeded, ValueError, KeyError, NameError, IndexError, TypeError) as exc:
        return dict(status='budget_exceeded' if isinstance(exc, EvaluationBudgetExceeded) else 'not_applicable',
                    analysis_method='hivm_aic_matrix_workload', measurement_scope='incomplete',
                    current_max_to_mean_load=None, reason=str(exc),
                    analysis_seconds=time.monotonic()-start, semantic_steps=budget.steps,
                    event_simulations=0)
