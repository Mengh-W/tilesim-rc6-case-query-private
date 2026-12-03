"""Experimental whole-logical-task search over additive matrix work only.

No simulator, safety checker or code transformation is invoked. An assignment is
an implementation proposal, not an executable MIR PlacementPlan.
"""
from core.performance_analysis.load_balance.solver import partition


def _loads(assignment, weights, core_count):
    result = [0] * core_count
    for core, weight in zip(assignment, weights):
        result[core] += weight
    return result


def _score(loads):
    return max(loads), sum(v*v for v in loads)


def _neighbor(assignment, weights, core_count, mode, budget):
    """Score deltas without allocating a full assignment for every neighbor."""
    loads = _loads(assignment, weights, core_count)
    base = _score(loads)
    best_score, change = base, None
    top = sorted(range(core_count), key=lambda c: (-loads[c], c))[:3]
    # Visit heavy source cores first to make bounded searches useful.
    order = sorted(range(len(weights)), key=lambda i: (-loads[assignment[i]], -weights[i], i))
    evaluated = 0
    exhausted = False
    for pos, i in enumerate(order):
        source = assignment[i]
        choices = sorted(range(core_count), key=lambda c: (loads[c], c)) if mode == 'move' else order[pos+1:]
        for choice in choices:
            target = choice if mode == 'move' else assignment[choice]
            if source == target:
                continue
            if evaluated == budget:
                exhausted = True
                break
            evaluated += 1
            delta = weights[i] if mode == 'move' else weights[i] - weights[choice]
            left, right = loads[source]-delta, loads[target]+delta
            remaining = next((loads[c] for c in top if c not in (source,target)), 0)
            score = (max(left,right,remaining), base[1]-loads[source]**2-loads[target]**2+left**2+right**2)
            if score < best_score:
                best_score, change = score, (i,choice)
        if exhausted:
            break
    proposal = list(assignment)
    if change is not None:
        i, choice = change
        if mode == 'move':
            proposal[i] = choice
        else:
            proposal[i], proposal[choice] = proposal[choice], proposal[i]
    return proposal, evaluated, change is not None, exhausted


def search_workload(units, core_count, *, max_rounds=16, max_neighbors=100000):
    """Multi-start LPT/original move/swap descent with a global scoring budget."""
    if type(core_count) is not int or core_count < 1:
        raise ValueError('core_count must be positive')
    for value in (max_rounds,max_neighbors):
        if type(value) is not int or value < 1:
            raise ValueError('search budgets must be positive integers')
    if not units:
        raise ValueError('No logical tasks to repartition')
    weights = [t['matrix_scalar_ops'] for t in units]
    original = [t['aic_core_id'] for t in units]
    if any(type(w) is not int or w < 0 for w in weights):
        raise ValueError('Task work must be a nonnegative integer')
    if any(type(c) is not int or not 0 <= c < core_count for c in original):
        raise ValueError('Invalid original AIC binding')
    seed = partition(weights,core_count,max_nodes=0)['assignment']
    original_loads = _loads(original,weights,core_count)
    seed_loads = _loads(seed,weights,core_count)
    fronts = [('original',list(original)), ('lpt',list(seed))]
    best, best_loads, source = list(original), original_loads, 'original'
    if max(seed_loads) < max(best_loads):
        best,best_loads,source = list(seed),seed_loads,'lpt'
    evaluated = 0
    rounds = 0
    history = []
    budget_hit = False
    for rounds in range(1,max_rounds+1):
        changed = False
        # Share the remaining work between both starts and both neighborhoods.
        quota = max(1,(max_neighbors-evaluated)//4)
        for name, assignment in fronts:
            for mode in ('move','swap'):
                remaining = max_neighbors-evaluated
                if remaining <= 0:
                    break
                proposal,count,moved,truncated = _neighbor(assignment,weights,core_count,mode,min(quota,remaining))
                evaluated += count
                budget_hit |= truncated
                if moved:
                    assignment[:] = proposal
                    changed = True
                    loads = _loads(assignment,weights,core_count)
                    history.append(dict(round=rounds,start=name,operation=mode,max_matrix_scalar_ops=max(loads)))
                    if max(loads) < max(best_loads):
                        best,best_loads,source = list(assignment),loads,name+'_'+mode
        if evaluated >= max_neighbors or not changed:
            break
    total = sum(weights)
    lower = max(max(weights), (total+core_count-1)//core_count)
    current = max(original_loads)
    candidate = max(best_loads)
    return dict(
        algorithm='lpt_and_original_move_swap', objective='minimize_max_additive_matrix_scalar_ops',
        selected_source=source, selected_is_original=best==original,
        current_max_matrix_scalar_ops=current, lpt_max_matrix_scalar_ops=max(seed_loads),
        candidate_max_matrix_scalar_ops=candidate,
        estimated_improvement_ratio=(current-candidate)/current if current else 0.0,
        estimated_has_better_strategy=candidate < current,
        candidate_max_to_mean_load=candidate/(total/core_count) if total else 0.0,
        lower_bound_matrix_scalar_ops=lower,
        additive_optimality_proven=candidate==lower,
        optimality_scope='integer_additive_matrix_work_only',
        candidate_core_workloads=[dict(aic_core_id=i,matrix_scalar_ops=v) for i,v in enumerate(best_loads)],
        candidate_task_assignment={t['task_id']:dict(aic_core_id=c) for t,c in zip(units,best)},
        logical_tasks=units, search_rounds=rounds, neighbor_evaluations=evaluated,
        max_neighbor_evaluations=max_neighbors, neighborhood_truncated=budget_hit,
        stop_reason='neighbor_budget' if evaluated>=max_neighbors else 'round_budget' if changed else 'no_improving_examined_neighbor',
        search_history=history, event_simulations=0,
        safety_checked=False, numerical_correctness_verified=False, latency_verified=False,
        implementation_description='Use candidate_task_assignment to select the physical AIC/CV group for each complete logical task; move its AIV partners consistently. This mapping is not an executable PlacementPlan and has not been checked for workspace, synchronization or numerical correctness.')
