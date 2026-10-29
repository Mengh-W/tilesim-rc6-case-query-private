# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Regression tests for the per-subtask RAW/WAR/WAW dependency tracker (P0/P1).

The key invariant under test (检视意见 1): WAR must keep the **max-end** prior read of a
region, NOT the latest-event read. The two only differ when two reads of the same region
land on DIFFERENT resources and the program-order-earlier one is slower (so it finishes
later). Under same-resource serialization (the common UB case) max-end == latest-event, so
a same-resource test cannot distinguish them and gives false confidence. The test below
forces the cross-resource, earlier-is-slower condition.
"""
from __future__ import annotations

from dataclasses import dataclass

from core.common.entity import CoreUnit
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.event_view import PredecessorKind
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner


@T.prim_func
def _war_cross_resource(
    A: T.Tensor((16,), "float16"),
    B: T.Tensor((16,), "float16"),
    O: T.Tensor((16,), "float16"),
):
    with T.task("t", grid=(1,), core_type="AIV") as i:
        u = T.alloc.ub((16,), "float16")
        T.copy(A[i], u)          # W0: write u (GM->UB, MTE2)
        T.copy(u, O[i])          # R1: read u (UB->GM, MTE3) -- program-order EARLIER, made SLOW
        r = T.compute.cast(u)    # R2: read u (VEC)          -- program-order LATER,  FAST
        T.copy(B[i], u)          # W1: write u -> WAR with R1 and R2


@T.prim_func
def _war_double_buffer_slot_reuse(
    A: T.Tensor((16,), "float16"),
    B: T.Tensor((16,), "float16"),
    C: T.Tensor((16,), "float16"),
    O: T.Tensor((16,), "float16"),
):
    with T.task("t", grid=(1,), core_type="AIV"):
        u = T.alloc.ub((32,), "float16")
        T.copy(A[0:16], u[0:16])       # W0: fill slot 0
        T.copy(u[0:16], O[0:16])       # R0: drain slot 0 slowly
        T.copy(B[0:16], u[16:32])      # W1: fill disjoint slot 1
        T.copy(C[0:16], u[0:16])       # W2: reuse slot 0 after R0


@dataclass
class _SlowMte3Duration:
    """UB->GM copy (AIV_MTE3) is slow; everything else fast -> forces R1.end > R2.end."""
    slow: float = 10.0
    fast: float = 1.0

    def estimate(self, event):  # DurationProvider protocol
        unit = event.resource.unit if event.resource else None
        return DurationResult(latency=self.slow if unit == CoreUnit.AIV_MTE3 else self.fast)


def _tail(base: str) -> str:
    return base.rsplit(":", 1)[-1]


def test_war_keeps_max_end_read_not_latest_event():
    func = dsl_to_mir(_war_cross_resource).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    res = EventEvaluator(
        cv_group_num=1, aiv_lanes_per_group=2, duration_provider=_SlowMte3Duration(),
        execution_plan=plan,
        retain_events=True,  # F4: events are not retained by default; this test inspects them
    ).run_func(func)
    t = res.timings
    reads_u = [e for e in res.events if e.reads and any(_tail(r.base) == "u" for r in e.reads)]
    writes_u = [e for e in res.events if e.writes and any(_tail(r.base) == "u" for r in e.writes)]
    assert len(reads_u) == 2 and len(writes_u) == 2

    r1 = next(e for e in reads_u if e.resource and e.resource.unit == CoreUnit.AIV_MTE3)  # slow
    r2 = next(e for e in reads_u if e.resource and e.resource.unit == CoreUnit.VEC)       # fast
    w1 = writes_u[-1]  # the later write (T.copy B->u) is the WAR source

    # Precondition: the distinguishing condition actually holds (cross-resource, earlier-is-slower).
    # If this ever fails, the test no longer distinguishes max-end from latest-event.
    assert t[r1.id].end > t[r2.id].end, (
        f"precondition violated: R1.end={t[r1.id].end} not > R2.end={t[r2.id].end}"
    )

    # The slower, program-order-EARLIER read (R1) must be a WAR predecessor of W1.
    # A buggy latest-event implementation would keep only R2 (id below) and drop R1.
    war_preds = {p.event_id for p in w1.predecessors if p.kind == PredecessorKind.WAR}
    assert r1.id in war_preds, (
        f"W1 missing WAR pred on slower earlier read R1 (id={r1.id}); "
        f"a latest-event impl would wrongly keep only R2 (id={r2.id}). war_preds={war_preds}"
    )
    # And W1 must not start before the slowest prior read finishes.
    assert t[w1.id].start + 1e-12 >= t[r1.id].end


def test_disjoint_write_does_not_drop_pending_reader_for_reused_slot():
    func = dsl_to_mir(_war_double_buffer_slot_reuse).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    res = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        duration_provider=_SlowMte3Duration(),
        execution_plan=plan,
        retain_events=True,
    ).run_func(func)
    timings = res.timings
    writes_u = [
        event
        for event in res.events
        if event.writes and any(_tail(region.base) == "u" for region in event.writes)
    ]
    slot0_read = next(
        event
        for event in res.events
        if event.reads
        and event.resource
        and event.resource.unit == CoreUnit.AIV_MTE3
        and any(_tail(region.base) == "u" for region in event.reads)
    )
    slot1_write = writes_u[1]
    slot0_reuse = writes_u[2]

    slot1_war_preds = {
        pred.event_id for pred in slot1_write.predecessors if pred.kind == PredecessorKind.WAR
    }
    assert slot0_read.id not in slot1_war_preds
    assert timings[slot1_write.id].start < timings[slot0_read.id].end

    slot0_war_preds = {
        pred.event_id for pred in slot0_reuse.predecessors if pred.kind == PredecessorKind.WAR
    }
    assert slot0_read.id in slot0_war_preds
    assert timings[slot0_reuse.id].start + 1e-12 >= timings[slot0_read.id].end
