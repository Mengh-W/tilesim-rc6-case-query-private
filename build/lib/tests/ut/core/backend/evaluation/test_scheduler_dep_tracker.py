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

import pytest

from core.common.entity import CoreUnit
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.event_view import PredecessorKind
from core.backend.evaluation.duration_provider import DurationResult
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.evaluation.graph_scheduler import GraphEventEvaluator
from core.backend.planning import DefaultExecutionPlanner


@T.prim_func
def _fixed_slot_with_unrelated_work(A: T.Tensor((16,), "float16"), B: T.Tensor((2, 16), "float16")):
    pipe = T.QueuePipe("stage", shape=(16,), dtype="float16", mem_loc="UB", capacity=1, fixed_slots=True)
    with T.task("writer", grid=(2,), core_type="AIV") as tile:
        scratch = T.alloc.ub((16,), "float16")
        T.compute.fill(scratch, 0.0)
        T.copy(A[0:16], pipe[0:16])
        pipe.push(token=tile, slot=0)
    with T.task("reader", grid=(2,), core_type="AIV") as tile:
        pipe.pop(token=tile)
        T.copy(pipe[0:16], B[tile, 0:16])
        scratch = T.alloc.ub((16,), "float16")
        T.compute.fill(scratch, 1.0)


class _FixedSlotDurations:
    def estimate(self, event):
        late = event.task_id == "reader" and event.resource.unit == CoreUnit.VEC
        return DurationResult(latency=100.0 if late else 1.0)

    def prepare(self, event):
        pass

    def initialize_history(self):
        pass

    def on_start(self, event, start):
        pass


@pytest.mark.parametrize("evaluator", [EventEvaluator, GraphEventEvaluator])
def test_fixed_slot_reuse_waits_for_data_read_and_allows_unrelated_work_to_overlap(evaluator):
    func = dsl_to_mir(_fixed_slot_with_unrelated_work).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=1).build_func(func)
    result = evaluator(cv_group_num=1, aiv_lanes_per_group=1, execution_plan=plan,
                       duration_provider=_FixedSlotDurations(), retain_events=True).run_func(func)
    by_unit = {(event.subtask_id, event.resource.unit): event for event in result.events}
    previous_read = by_unit["reader(0,)", CoreUnit.AIV_MTE3]
    unrelated = by_unit["reader(0,)", CoreUnit.VEC]
    next_write = by_unit["writer(1,)", CoreUnit.AIV_MTE2]
    # The writer's first operation is an independent vector fill. The next
    # token overwrites the slot in its second operation on MTE2.
    assert previous_read.id in {pred.event_id for pred in next_write.predecessors}
    assert result.timings[previous_read.id].end <= result.timings[next_write.id].start
    assert result.timings[next_write.id].start < result.timings[unrelated.id].end


@T.prim_func
def _replace_last_consumed_token(A: T.Tensor((16,), "float16"), B: T.Tensor((2, 16), "float16")):
    p = T.QueuePipe("tiles", shape=(16,), mem_loc="UB", capacity=1, fixed_slots=True)
    with T.task("seed", grid=(1,), core_type="AIV") as i:
        T.copy(A[0:16], p[0:16])
        p.push(token=8, slot=0)
    with T.task("handoff", grid=(1,), core_type="AIV") as i:
        p.pop(token=8)
        T.copy(p[0:16], B[0, 0:16])
        T.copy(A[0:16], p[0:16])
        T.copy(p[0:16], B[1, 0:16])
        p.push(token=2, slot=0)
    with T.task("consumer", grid=(1,), core_type="AIV") as i:
        p.pop(token=2)
        T.compute.rsqrt(p[0:16], count=16)


@pytest.mark.parametrize("evaluator", [EventEvaluator, GraphEventEvaluator])
def test_last_reader_can_write_and_read_back_new_token_in_same_task(evaluator):
    func = dsl_to_mir(_replace_last_consumed_token).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=1).build_func(func)
    result = evaluator(cv_group_num=1, aiv_lanes_per_group=1, execution_plan=plan,
                       duration_provider=_FixedSlotDurations(), retain_events=True).run_func(func)
    handoff = sorted((e for e in result.events if e.task_id == "handoff"), key=lambda e: e.id)
    old_read, new_write, read_back = handoff
    assert [old_read.reads[0].attrs["token"], new_write.writes[0].attrs["token"],
            read_back.reads[0].attrs["token"]] == [8, 2, 2]
    assert result.timings[old_read.id].end <= result.timings[new_write.id].start
    assert result.timings[new_write.id].end <= result.timings[read_back.id].start


SCORE_SLOTS = T.define_symbol(1)


@T.prim_func
def _staged_score():
    p = T.QueuePipe(shape=(32,), dtype="float32", mem_loc="GM", capacity=2, fixed_slots=True)
    with T.task("seed", grid=(2,), core_type="AIV") as t:
        q = T.alloc.ub((32,), "float32")
        T.copy(q, p[0:32])
        p.push(token=t, slot=t % SCORE_SLOTS, stage=0)
    with T.task("transform", grid=(2,), core_type="AIV") as t:
        p.pop(token=t, stage=0)
        q = T.alloc.ub((8,), "float32")
        p_half = p.view(dtype="float16")
        half = T.alloc.ub((16,), "float16")
        T.copy(p[0:8], q)
        T.copy(half, p_half[16:32])
        T.copy(p[16:24], q)
        p.push(token=t, slot=t % SCORE_SLOTS, stage=1)
    with T.task("reader", grid=(2,), core_type="AIV") as t:
        p.pop(token=t, stage=1)
        p_half = p.view(dtype="float16")
        half = T.alloc.ub((16,), "float16")
        T.copy(p_half[16:32], half)
        T.compute.fill(half, 0.0)
    with T.task("replace", grid=(2,), core_type="AIV") as t:
        p_half = p.view(dtype="float16")
        half = T.alloc.ub((16,), "float16")
        T.copy(half, p_half[16:32])
        p.push(token=t, slot=t % SCORE_SLOTS, stage=2)
    with T.task("finish", grid=(2,), core_type="AIV") as t:
        p.pop(token=t, stage=2)
        p_half = p.view(dtype="float16")
        half = T.alloc.ub((16,), "float16")
        T.copy(p_half[16:32], half)


@pytest.mark.parametrize("evaluator", [EventEvaluator, GraphEventEvaluator])
def test_same_token_stages_keep_access_dtype_and_slot_lifetime(evaluator):
    func = dsl_to_mir(_staged_score, {"SCORE_SLOTS": 1}).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=1).build_func(func)
    result = evaluator(cv_group_num=1, aiv_lanes_per_group=1, execution_plan=plan,
                       duration_provider=_FixedSlotDurations(), retain_events=True).run_func(func)
    def events(task):
        return sorted((e for e in result.events if e.subtask_id == task), key=lambda e: e.id)

    first_read, write, second_read = events("transform(0,)")
    regions = (first_read.reads[0], write.writes[0], second_read.reads[0])
    assert [region.attrs["stage"] for region in regions] == [0, 1, 0]
    assert [region.dtype for region in regions] == ["float32", "float16", "float32"]
    assert all(region.attrs["workspace_slot"] == 0 for region in regions)
    read, unrelated = events("reader(0,)")
    rewrite, = events("replace(0,)")
    assert read.id in {p.event_id for p in rewrite.predecessors if p.kind is PredecessorKind.SYNC}
    assert result.timings[read.id].end <= result.timings[rewrite.id].start < result.timings[unrelated.id].end
    last_read, = events("finish(0,)")
    reuse, = events("seed(1,)")
    assert last_read.id in {pred.event_id for pred in reuse.predecessors if pred.kind is PredecessorKind.SYNC}
    assert result.timings[last_read.id].end <= result.timings[reuse.id].start


@pytest.mark.parametrize("evaluator", [EventEvaluator, GraphEventEvaluator])
def test_other_slot_can_start_while_first_token_is_being_read(evaluator):
    func = dsl_to_mir(_staged_score, {"SCORE_SLOTS": 2}).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=1,
                                   task_priority={"seed": 0, "transform": 1}).build_func(func)
    result = evaluator(cv_group_num=1, aiv_lanes_per_group=1, execution_plan=plan,
                       duration_provider=_FixedSlotDurations(), retain_events=True).run_func(func)
    first_read = next(e for e in result.events if e.subtask_id == "transform(0,)")
    next_write = next(e for e in result.events if e.subtask_id == "seed(1,)")
    assert first_read.reads[0].attrs["workspace_slot"] == 0
    assert next_write.writes[0].attrs["workspace_slot"] == 1
    read, write = result.timings[first_read.id], result.timings[next_write.id]
    assert max(read.start, write.start) < min(read.end, write.end)


@T.prim_func
def _forward_stage_without_copy():
    p = T.QueuePipe(shape=(16,), dtype="float16", capacity=1, fixed_slots=True)
    with T.task("seed", grid=(1,), core_type="AIV") as t:
        src = T.alloc.ub((16,), "float16")
        T.copy(src, p[0:16])
        p.push(token=t, slot=0)
    with T.task("forward", grid=(1,), core_type="AIV") as t:
        p.pop(token=t)
        p.push(token=t, slot=0, stage=1)
    with T.task("read", grid=(1,), core_type="AIV") as t:
        p.pop(token=t, stage=1)
        dst = T.alloc.ub((16,), "float16")
        T.copy(p[0:16], dst)


@pytest.mark.parametrize("evaluator", [EventEvaluator, GraphEventEvaluator])
def test_republication_without_a_copy_preserves_dependency_on_initial_write(evaluator):
    func = dsl_to_mir(_forward_stage_without_copy).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=1).build_func(func)
    result = evaluator(cv_group_num=1, aiv_lanes_per_group=1, execution_plan=plan,
                       duration_provider=_FixedSlotDurations(), retain_events=True).run_func(func)
    seed, read = sorted(result.events, key=lambda e: e.id)
    assert seed.id in {p.event_id for p in read.predecessors}
    assert result.timings[seed.id].end <= result.timings[read.id].start


HALF_READ = T.define_symbol(1)


@T.prim_func
def _split_or_full_read(A: T.Tensor((16,), "float16"), B: T.Tensor((2, 2, 16), "float16")):
    p = T.BroadcastPipe("stage", shape=(16,), mem_loc="UB", capacity=1, fixed_slots=True)
    with T.task("writer", grid=(2,), core_type="AIV") as tile:
        T.copy(A[0:16], p[0:16])
        p.push(token=tile, slot=0)
    with T.task("reader", grid=(2, 2), core_type="AIV") as (tile, lane):
        p.pop(token=tile, consumer=lane)
        start = lane * 8 if HALF_READ else 0
        width = 8 if HALF_READ else 16
        T.copy(p[start:start + width], B[tile, lane, 0:width])


@pytest.mark.parametrize("half_read", [False, True], ids=["full", "halves"])
def test_fixed_broadcast_next_write_depends_on_both_actual_reads(half_read):
    func = dsl_to_mir(_split_or_full_read, {"HALF_READ": half_read}).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(func)
    result = GraphEventEvaluator(cv_group_num=1, aiv_lanes_per_group=2, execution_plan=plan,
                                 duration_provider=_FixedSlotDurations(), retain_events=True).run_func(func)
    copies = {e.subtask_id: e for e in result.events}
    readers = [copies[f"reader(0, {lane})"] for lane in range(2)]
    next_write = copies["writer(1,)"]
    assert [(r.reads[0].offsets, r.reads[0].sizes) for r in readers] == (
        [((0,), (8,)), ((8,), (8,))] if half_read else [((0,), (16,)), ((0,), (16,))]
    )
    for reader in readers:
        assert reader.id in {p.event_id for p in next_write.predecessors}
        assert result.timings[reader.id].end <= result.timings[next_write.id].start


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
