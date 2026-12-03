"""Bitset snapshots and slot reuse must preserve exact DAG reachability."""
import random
import pytest
from core.backend.evaluation.completion_clock import CompletionClock
from core.backend.evaluation.hivm_shared_state import _CrossTaskMemoryAudit
from core.backend.evaluation.evaluator import EventEvaluator
from core.frontend.ir.mir.event_view import PredecessorKind
from .test_review_index_and_compatibility import audit_event, region


@pytest.mark.parametrize('seed', range(5))
def test_forks_joins_pruning_and_recycled_slots_match_dag_oracle(seed):
    rng = random.Random(seed)
    audit = _CrossTaskMemoryAudit(EventEvaluator())
    ancestors, live = {}, []
    for i in range(800):
        event = audit_event(i, 'task', region(0))
        event.reads = []; event.writes = []
        parents = rng.sample(live, min(len(live), rng.randrange(4)))
        expected = {i}
        for p in parents:
            kind = rng.choice([PredecessorKind.SYNC, PredecessorKind.ISSUE])
            event.add_predecessor(p, kind, 'oracle')
            if kind != PredecessorKind.ISSUE:
                expected.update(ancestors[p])
        ancestors[i] = expected
        audit.check(event)
        live.append(i)
        for past, (slot, _) in audit.stamps.items():
            assert bool(audit.clocks[i].get(slot, 0)) == (past in expected)
        if i % 7 == 0:
            live = rng.sample(live, min(len(live), 12))
            audit.prune(live)
            for current in live:
                for past, (slot, _) in audit.stamps.items():
                    assert bool(audit.clocks[current].get(slot, 0)) == (past in ancestors[current])
    assert audit.next_slot <= 19


def test_snapshot_union_and_retention_do_not_mutate_forks():
    clock = CompletionClock(); clock.add(10000)
    saved = clock.copy()
    clock.add(0); clock.retain(1)
    assert list(saved) == [10000] and list(clock) == [0]
    clock.merge(saved)
    assert dict(clock) == {0: 1, 10000: 1}
