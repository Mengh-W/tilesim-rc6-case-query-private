"""Budgeted, deterministic simulator search with the original plan as incumbent.

Only entire tasks move. This is best-observed search, not a global optimum proof.
"""
from heapq import nsmallest
import math


def _neighbors(assignment, weights, core_count, mode, excluded):
    loads = [0.0] * core_count
    for core, weight in zip(assignment, weights):
        loads[core] += weight
    for i, source in enumerate(assignment):
        choices = range(core_count) if mode == 'move' else range(i + 1, len(assignment))
        for choice in choices:
            target = choice if mode == 'move' else assignment[choice]
            if source == target:
                continue
            delta = weights[i] if mode == 'move' else weights[i] - weights[choice]
            candidate_loads = loads.copy()
            candidate_loads[source] -= delta
            candidate_loads[target] += delta
            proposal = list(assignment)
            proposal[i] = target
            if mode == 'swap':
                proposal[choice] = source
            proposal = tuple(proposal)
            if proposal not in excluded:
                # This score only orders experiments; selection uses full simulation.
                yield (max(candidate_loads), sum(v*v for v in candidate_loads), proposal)


def search_placements(original, seed, weights, core_count, evaluate, baseline, *, max_evaluations=12):
    """Count the already evaluated baseline against the total evaluation budget.

    Equal-time candidates never displace the incumbent. Inputs are not mutated.
    Exceptions from the simulator propagate rather than hiding model failures.
    """
    if type(max_evaluations) is not int or max_evaluations < 1:
        raise ValueError('max_evaluations must be a positive integer')
    original, seed = tuple(original), tuple(seed)
    if len(original) != len(weights) or len(seed) != len(weights):
        raise ValueError('placement and weight lengths must match')
    if core_count < 1 or any(type(c) is not int or not 0 <= c < core_count for c in original + seed):
        raise ValueError('invalid core assignment')
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('task weights must be finite and nonnegative')
    if not math.isfinite(baseline.latency) or baseline.latency < 0:
        raise ValueError('invalid baseline latency')
    best, result, selected_source = original, baseline, 'original'
    visited = {original}
    history = [dict(source='original', latency_us=baseline.latency)]

    def trial(assignment, source):
        nonlocal best, result, selected_source
        visited.add(assignment)
        candidate = evaluate(assignment)
        if not math.isfinite(candidate.latency) or candidate.latency < 0:
            raise ValueError('invalid candidate latency')
        history.append(dict(source=source, latency_us=candidate.latency))
        if candidate.latency < result.latency:
            best, result, selected_source = assignment, candidate, source

    if seed not in visited and len(history) < max_evaluations:
        trial(seed, 'additive_solver')
    exhausted = False
    while len(history) < max_evaluations:
        # Explore both starts, including moves and swaps, without allowing one
        # neighborhood to consume the entire budget. Rank deterministically.
        starts = [('incumbent', best), ('additive_seed', seed)]
        proposals = []
        excluded = visited.copy()
        for name, start in starts:
            for mode in ('move', 'swap'):
                nearest = nsmallest(1, _neighbors(start, weights, core_count, mode, excluded))
                if nearest:
                    assignment = nearest[0][2]
                    excluded.add(assignment)
                    proposals.append((assignment, name + '_' + mode))
        if not proposals:
            exhausted = True
            break
        for assignment, source in proposals:
            if len(history) == max_evaluations:
                break
            trial(assignment, source)
    return best, result, dict(
        algorithm='baseline_and_additive_seed_move_swap_search',
        baseline_included=True, selected_source=selected_source,
        selected_is_original=best == original, evaluations=len(history),
        max_evaluations=max_evaluations, evaluated_candidates=history,
        stop_reason='neighborhood_exhausted' if exhausted else 'evaluation_budget_exhausted',
        global_optimality_proven=False,
    )
