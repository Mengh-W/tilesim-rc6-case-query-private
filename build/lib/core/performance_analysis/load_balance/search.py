"""Search a cached additive objective, then validate a small shortlist.

Only complete tasks move. Full simulation, never the surrogate score, decides
whether to replace the original plan. No global optimality claim is made.
"""
from heapq import nsmallest
import math

from core.backend.evaluation.budget import EvaluationBudgetExceeded


def _score(assignment, weights, core_count):
    loads = [0.0] * core_count
    for core, weight in zip(assignment, weights):
        loads[core] += weight
    return max(loads), sum(v * v for v in loads), tuple(assignment)


def _neighbors(assignment, weights, core_count, mode, excluded, budget=None):
    loads = [0.0] * core_count
    for core, weight in zip(assignment, weights):
        loads[core] += weight
    top = sorted(range(core_count), key=lambda c: loads[c], reverse=True)[:3]
    squares = sum(v * v for v in loads)
    best = None
    for i, source in enumerate(assignment):
        choices = range(core_count) if mode == 'move' else range(i + 1, len(assignment))
        for choice in choices:
            target = choice if mode == 'move' else assignment[choice]
            if source == target:
                continue
            if budget is not None:
                if budget[0] == 0:
                    return
                budget[0] -= 1
            delta = weights[i] if mode == 'move' else weights[i] - weights[choice]
            left, right = loads[source] - delta, loads[target] + delta
            other = next((loads[c] for c in top if c not in (source, target)), 0.0)
            score = (max(left, right, other),
                     squares - loads[source]**2 - loads[target]**2 + left**2 + right**2)
            if best is not None and score > best[:2]:
                continue
            if best is not None and score == best[:2]:
                # Compare the virtual assignment without allocating a full tuple.
                smaller = False
                for j, value in enumerate(assignment):
                    value = target if j == i else source if mode == 'swap' and j == choice else value
                    if value != best[2][j]:
                        smaller = value < best[2][j]
                        break
                if not smaller:
                    continue
            proposal = list(assignment)
            proposal[i] = target
            if mode == 'swap':
                proposal[choice] = source
            proposal = tuple(proposal)
            if proposal not in excluded:
                best = (*score, proposal)
                yield best


def search_placements(original, seed, weights, core_count, evaluate, baseline, *,
                      max_evaluations=3, max_search_rounds=16, max_neighbors=100000):
    """Cache task costs once; search without calling the event simulator.

    max_evaluations includes the baseline. Search rounds have a separate budget.
    The shortlist retains the additive seed and explores both move/swap paths;
    the proxy need not predict resource contention, so ties are explored too.
    """
    for name, value in [('max_evaluations', max_evaluations), ('max_search_rounds', max_search_rounds), ('max_neighbors', max_neighbors)]:
        if type(value) is not int or value < 1:
            raise ValueError(name + ' must be a positive integer')
    original, seed = tuple(original), tuple(seed)
    weights = tuple(weights)
    if len(original) != len(weights) or len(seed) != len(weights):
        raise ValueError('placement and weight lengths must match')
    if type(core_count) is not int or core_count < 1 or any(type(c) is not int or not 0 <= c < core_count for c in original + seed):
        raise ValueError('invalid core assignment')
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('task weights must be finite and nonnegative')
    if not math.isfinite(baseline.latency) or baseline.latency < 0:
        raise ValueError('invalid baseline latency')

    pool = {original: 'original'}
    pool.setdefault(seed, 'additive_solver')
    fronts = [('original', original), ('additive_seed', seed)]
    neighbor_budget = [max_neighbors]
    rounds = 0
    if max_evaluations > 1:
        for rounds in range(1, max_search_rounds + 1):
            next_fronts = []
            for name, start in fronts:
                for mode in ('move', 'swap'):
                    # Bound retained candidates; do not store every neighbor.
                    nearest = nsmallest(1, _neighbors(start, weights, core_count, mode, pool, neighbor_budget))
                    if nearest:
                        candidate = nearest[0][2]
                        pool[candidate] = name + '_' + mode
                        next_fronts.append((name, candidate))
            if not next_fronts or neighbor_budget[0] == 0:
                break
            # Two deterministic search fronts; all their proposals remain in
            # the pool even if they are not selected for further expansion.
            fronts = nsmallest(2, next_fronts, key=lambda item: _score(item[1], weights, core_count))

    candidates = sorted((a for a in pool if a != original),
                        key=lambda a: _score(a, weights, core_count))
    shortlist = []
    if seed != original and max_evaluations > 1:
        shortlist.append(seed)
    shortlist.extend(a for a in candidates if a not in shortlist)
    shortlist = shortlist[:max_evaluations - 1]
    best, result, selected_source = original, baseline, 'original'
    history = [dict(source='original', latency_us=baseline.latency,
                    estimated_max_load_us=_score(original, weights, core_count)[0])]
    # Deliberately after search: no move/swap triggers full simulation.
    interrupted = None
    attempts = 1
    for assignment in shortlist:
        attempts += 1
        try:
            candidate = evaluate(assignment)
        except EvaluationBudgetExceeded as exc:
            interrupted = str(exc)
            break
        if not math.isfinite(candidate.latency) or candidate.latency < 0:
            raise ValueError('invalid candidate latency')
        source = pool[assignment]
        history.append(dict(source=source, latency_us=candidate.latency,
                            estimated_max_load_us=_score(assignment, weights, core_count)[0]))
        if candidate.latency < result.latency:
            best, result, selected_source = assignment, candidate, source
    return best, result, dict(
        algorithm='cached_load_search_then_full_validation',
        baseline_included=True, selected_source=selected_source,
        selected_is_original=best == original, evaluations=len(history),
        max_evaluations=max_evaluations, evaluated_candidates=history,
        attempted_evaluations=attempts, validation_interrupted=interrupted,
        search_rounds=rounds, max_search_rounds=max_search_rounds,
        surrogate_evaluations=max_neighbors - neighbor_budget[0],
        max_neighbors=max_neighbors,
        surrogate_stop_reason='neighbor_budget_exhausted' if neighbor_budget[0] == 0 else 'search_completed', retained_candidates=len(pool),
        full_simulations_during_search=0,
        stop_reason='simulation_budget_exceeded' if interrupted else 'validation_budget_exhausted' if len(history) == max_evaluations else 'shortlist_exhausted',
        global_optimality_proven=False,
    )
