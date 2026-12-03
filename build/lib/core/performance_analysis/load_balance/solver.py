"""Identical-core makespan partitioning with a bounded exact search.

Optimality applies to fixed additive task weights, not the event simulator.
"""
import math


def partition(weights, core_count, *, max_nodes=100000):
    if type(core_count) is not int or core_count < 1:
        raise ValueError('core_count must be a positive integer')
    if type(max_nodes) is not int or max_nodes < 0:
        raise ValueError('max_nodes must be a nonnegative integer')
    if any(not math.isfinite(w) or w < 0 for w in weights):
        raise ValueError('task weights must be finite and nonnegative')
    order = sorted(range(len(weights)), key=lambda i: (-weights[i], i))
    loads = [0.0] * core_count
    best = [0] * len(weights)
    for i in order:
        core = min(range(core_count), key=lambda c: (loads[c], c))
        best[i] = core
        loads[core] += weights[i]
    upper = max(loads)
    lower = max(max(weights, default=0), sum(weights) / core_count)
    tolerance = max(1e-12, upper * 1e-12)
    visited = 0
    exhausted = False
    assignment = [0] * len(weights)
    loads = [0.0] * core_count

    def search(depth):
        nonlocal visited, exhausted, upper, best
        if upper <= lower + tolerance:
            return
        if visited >= max_nodes:
            exhausted = True
            return
        visited += 1
        if depth == len(order):
            upper = max(loads)
            best = assignment.copy()
            return
        i = order[depth]
        seen = set()
        for core in sorted(range(core_count), key=lambda c: (loads[c], c)):
            load = loads[core]
            if load in seen or load + weights[i] >= upper - tolerance:
                continue
            seen.add(load)
            assignment[i] = core
            loads[core] += weights[i]
            search(depth + 1)
            loads[core] = load
            if exhausted or upper <= lower + tolerance:
                return

    # Bound recursion depth and work for large workloads. LPT remains available.
    if len(weights) <= 24:
        search(0)
    else:
        exhausted = True
    proven = upper <= lower + tolerance or not exhausted
    return dict(assignment=best, makespan_us=upper,
                lower_bound_us=upper if proven else lower,
                optimal=proven, search_nodes=visited,
                algorithm='lpt_branch_and_bound' if visited else 'lpt',
                optimality_scope='fixed_additive_task_weights')
