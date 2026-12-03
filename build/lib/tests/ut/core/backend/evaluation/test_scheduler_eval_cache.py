# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""EventEvaluator cache-mode integration tests (Phase 1: copy path)."""
from __future__ import annotations

import pytest

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.effects import TensorRegion
from core.frontend.ir.mir.event_view import Event
from core.backend.evaluation.cache_tracker import CacheCapacityDeadlock, CacheId, CacheMode
from core.backend.evaluation.cache_effects import cache_effect_from_vec, cache_key, is_inplace_copy
from core.backend.evaluation.evaluator import EventEvaluator
from core.backend.planning import DefaultExecutionPlanner
from core.backend.planning.subtask_graph import SubTaskGraph


# A 128-elem fp16 tile = 256 bytes. GM -> UB (reserve UB), UB -> GM (release UB).
@T.prim_func
def _ub_copy(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("t", grid=(1, 2), core_type="AIV") as (bid, lane):
        a_ub = T.alloc.ub((128,), "float16")
        T.copy(A[lane], a_ub)
        T.copy(a_ub, B[lane])


# GM -> L1 (reserve L1) on an AIC task.
@T.prim_func
def _l1_copy(A: T.Tensor((1024,), "float16")):
    with T.task("t", grid=(1,), core_type="AIC") as bid:
        a_l1 = T.alloc.l1((128,), "float16")
        T.copy(A[bid], a_l1)


# Two distinct UB buffers: GM->a_ub, a_ub->b_ub (same mem_loc, different buffer),
# b_ub->GM. The a_ub->b_ub copy must reserve b_ub (not be skipped as in-place).
@T.prim_func
def _ub_to_ub(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16")):
    with T.task("t", grid=(1, 1), core_type="AIV") as (bid, lane):
        a_ub = T.alloc.ub((128,), "float16")
        b_ub = T.alloc.ub((128,), "float16")
        T.copy(A[bid], a_ub)
        T.copy(a_ub, b_ub)
        T.copy(b_ub, B[bid])


def _run(func, cache_mode, cache_capacities=None):
    f = dsl_to_mir(func).funcs[0]
    plan = DefaultExecutionPlanner(cv_group_num=1, aiv_lanes_per_group=2).build_func(f)
    evaluator = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        cache_mode=cache_mode,
        cache_capacities=cache_capacities or {},
        execution_plan=plan,
    )
    return evaluator.run_func(f).operator_result


# --------------------------------------------------------------------------- #
# 1. off == baseline (no cache_summary), record does not change latency
# --------------------------------------------------------------------------- #
def test_off_does_not_emit_cache_summary_and_record_matches_latency():
    off = _run(_ub_copy, CacheMode.OFF)
    record = _run(_ub_copy, CacheMode.RECORD)
    assert "cache" not in off._diagnostics
    assert "cache" in record._diagnostics
    assert off.latency == record.latency  # record never blocks


# --------------------------------------------------------------------------- #
# 2. record tracks UB peak without blocking
# --------------------------------------------------------------------------- #
def test_record_tracks_ub_peak():
    record = _run(_ub_copy, CacheMode.RECORD)
    peak = record._diagnostics["cache"]["summary"]["peak_used_by_cache"]
    ub_keys = [value for key, value in peak.items() if key.startswith("UB")]
    assert ub_keys, "expected a UB peak entry"
    assert all(value > 0 for value in ub_keys)


def test_record_tracks_l1_peak():
    record = _run(_l1_copy, CacheMode.RECORD)
    peak = record._diagnostics["cache"]["summary"]["peak_used_by_cache"]
    l1_keys = [value for key, value in peak.items() if key.startswith("L1")]
    assert l1_keys and all(value > 0 for value in l1_keys)


# --------------------------------------------------------------------------- #
# 3. enforce: when the workload fits, latency == off
# --------------------------------------------------------------------------- #
def test_enforce_fits_matches_off_latency():
    off = _run(_ub_copy, CacheMode.OFF)
    enforce = _run(_ub_copy, CacheMode.ENFORCE, {MemLoc.UB: 196608})  # real 910B UB size
    assert enforce.latency == off.latency
    assert enforce._diagnostics["cache"]["summary"]["mode"] == "enforce"


# --------------------------------------------------------------------------- #
# 4. enforce: over-capacity -> deadlock (no silent fallback)
# --------------------------------------------------------------------------- #
def test_enforce_over_capacity_raises_deadlock():
    with pytest.raises(CacheCapacityDeadlock) as exc_info:
        _run(_ub_copy, CacheMode.ENFORCE, {MemLoc.UB: 1})  # 1-byte UB can never hold a tile
    err = exc_info.value
    assert err.cache_id.mem_loc == MemLoc.UB
    assert err.required > err.capacity
    assert err.event_id is not None


# --------------------------------------------------------------------------- #
# 5. UB -> GM finish releases UB (release action appears in the timeline)
# --------------------------------------------------------------------------- #
def test_ub_to_gm_releases_ub_in_timeline():
    record = _run(_ub_copy, CacheMode.RECORD)
    timeline = record._diagnostics["cache"]["timeline"]
    releases = [a for a in timeline if a["action"] == "release" and a["mem_loc"] == "UB"]
    reserves = [a for a in timeline if a["action"] == "reserve" and a["mem_loc"] == "UB"]
    assert reserves, "expected UB reserve actions for GM->UB copies"
    assert releases, "expected UB release actions when UB->GM consumes the tile"


# --------------------------------------------------------------------------- #
# Fix #1: cache key must distinguish slices of the same buffer
# --------------------------------------------------------------------------- #
def test_cache_key_distinguishes_slices_of_same_buffer():
    same_buf = "ub_tile"
    slice_a = TensorRegion(same_buf, (0,), (128,), MemLoc.UB, "float16")
    slice_b = TensorRegion(same_buf, (128,), (128,), MemLoc.UB, "float16")
    assert cache_key(slice_a) != cache_key(slice_b)
    # Same slice of the same buffer is still identical (reserve<->release must match).
    assert cache_key(slice_a) == cache_key(
        TensorRegion(same_buf, (0,), (128,), MemLoc.UB, "float16")
    )


def test_is_inplace_copy_only_for_identical_region():
    buf = "ub_tile"
    region = TensorRegion(buf, (0,), (128,), MemLoc.UB, "float16")
    assert is_inplace_copy(region, TensorRegion(buf, (0,), (128,), MemLoc.UB, "float16"))
    # Different offsets (a different slice) is NOT in-place.
    assert not is_inplace_copy(region, TensorRegion(buf, (128,), (128,), MemLoc.UB, "float16"))
    # Different buffer is NOT in-place.
    assert not is_inplace_copy(region, TensorRegion("other", (0,), (128,), MemLoc.UB, "float16"))


# --------------------------------------------------------------------------- #
# Fix #2: a same-mem_loc copy between two buffers must reserve the destination
# --------------------------------------------------------------------------- #
def test_same_mem_loc_different_buffer_copy_reserves_destination():
    record = _run(_ub_to_ub, CacheMode.RECORD)
    peak = record._diagnostics["cache"]["summary"]["peak_used_by_cache"]
    # Each UB tile is 128 * 2 = 256 bytes. During the a_ub->b_ub copy both are
    # resident, so peak must exceed a single tile (proving b_ub was reserved).
    ub_peak = [value for key, value in peak.items() if key.startswith("UB")]
    assert ub_peak, "expected a UB peak entry"
    assert max(ub_peak) > 256, f"expected UB peak > one tile (256B); got {ub_peak}"


# --------------------------------------------------------------------------- #
# Phase 2: MMAD / GEMM L0C accumulate rules (plan tests 6-8)
# --------------------------------------------------------------------------- #
# Two accumulate MMADs into the SAME L0C tile.
@T.prim_func
def _gemm_acc_same_tile(A: T.Tensor((16, 16), "float16"), B: T.Tensor((16, 16), "float16"), C: T.Tensor((16, 16), "float16")):
    with T.task("g", grid=(1,), core_type="AIC") as bid:
        a = T.alloc.l0a((16, 16), "float16")
        b = T.alloc.l0b((16, 16), "float16")
        c = T.alloc.l0c((16, 16), "float16")
        T.copy(A[bid], a)
        T.copy(B[bid], b)
        T.compute.gemm(a, b, c)
        T.compute.gemm(a, b, c)  # accumulate into the same l0c tile
        T.copy(c, C[bid])


# Two MMADs into DIFFERENT L0C tiles.
@T.prim_func
def _gemm_two_tiles(A: T.Tensor((16, 16), "float16"), B: T.Tensor((16, 16), "float16"), C: T.Tensor((16, 16), "float16")):
    with T.task("g", grid=(1,), core_type="AIC") as bid:
        a = T.alloc.l0a((16, 16), "float16")
        b = T.alloc.l0b((16, 16), "float16")
        c1 = T.alloc.l0c((16, 16), "float16")
        c2 = T.alloc.l0c((16, 16), "float16")
        T.copy(A[bid], a)
        T.copy(B[bid], b)
        T.compute.gemm(a, b, c1)
        T.compute.gemm(a, b, c2)  # new l0c tile


# MMAD, then L0C->GM drain, then MMAD accumulate into the drained tile.
@T.prim_func
def _gemm_acc_after_drain(A: T.Tensor((16, 16), "float16"), B: T.Tensor((16, 16), "float16"), C: T.Tensor((16, 16), "float16")):
    with T.task("g", grid=(1,), core_type="AIC") as bid:
        a = T.alloc.l0a((16, 16), "float16")
        b = T.alloc.l0b((16, 16), "float16")
        c = T.alloc.l0c((16, 16), "float16")
        T.copy(A[bid], a)
        T.copy(B[bid], b)
        T.compute.gemm(a, b, c)
        T.copy(c, C[bid])        # L0C -> GM drains the tile
        T.compute.gemm(a, b, c)  # accumulate into a seen-but-released tile


# 6. Same l0c_key accumulate is allowed even when L0C is full.
def test_mmad_accumulate_same_l0c_key_allowed_when_full():
    # One L0C tile = 16*16*2 = 512 bytes; capacity set to exactly one tile.
    result = _run(_gemm_acc_same_tile, CacheMode.ENFORCE, {MemLoc.L0C: 512})
    assert result.latency > 0
    l0c_peak = [v for k, v in result._diagnostics["cache"]["summary"]["peak_used_by_cache"].items() if k.startswith("L0C")]
    assert l0c_peak and max(l0c_peak) == 512  # second MMAD added no footprint


# 7. A new l0c_key MMAD must wait for drain; with no scheduled drain it deadlocks.
def test_mmad_new_l0c_key_when_full_raises():
    with pytest.raises(CacheCapacityDeadlock):
        _run(_gemm_two_tiles, CacheMode.ENFORCE, {MemLoc.L0C: 512})


# 8. accumulate into a seen-but-released L0C tile is an error (no silent reuse).
def test_mmad_accumulate_into_released_l0c_raises():
    with pytest.raises(CacheCapacityDeadlock):
        _run(_gemm_acc_after_drain, CacheMode.ENFORCE, {MemLoc.L0C: 1024})


def test_mmad_accumulate_into_released_l0c_warns_in_record_mode():
    # In record mode the same situation must not raise; it records an overflow.
    result = _run(_gemm_acc_after_drain, CacheMode.RECORD, {MemLoc.L0C: 1024})
    assert result._diagnostics["cache"]["summary"]["overflow_count"] >= 1


# --------------------------------------------------------------------------- #
# Phase 3: UB vec footprint + in-place detection (plan test 9)
# --------------------------------------------------------------------------- #
@T.prim_func
def _vec_add(A: T.Tensor((1024,), "float16"), B: T.Tensor((1024,), "float16"), C: T.Tensor((1024,), "float16")):
    with T.task("t", grid=(1, 1), core_type="AIV") as (bid, lane):
        a_ub = T.alloc.ub((128,), "float16")
        b_ub = T.alloc.ub((128,), "float16")
        c_ub = T.alloc.ub((128,), "float16")
        T.copy(A[bid], a_ub)
        T.copy(B[bid], b_ub)
        c_ub = T.compute.add(a_ub, b_ub)  # vec compute -> new UB output reserved
        T.copy(c_ub, C[bid])


def test_vec_compute_reserves_new_ub_output():
    record = _run(_vec_add, CacheMode.RECORD)
    peak = record._diagnostics["cache"]["summary"]["peak_used_by_cache"]
    ub_peak = [v for k, v in peak.items() if k.startswith("UB")]
    # a_ub + b_ub (GM->UB) + c_ub (vec add) = 3 * 256B resident during the add.
    assert ub_peak and max(ub_peak) >= 768, f"expected UB peak >= 768 (3 tiles); got {ub_peak}"


def _vec_event(out_storage_key: str) -> Event:
    a = TensorRegion("a", (0,), (128,), MemLoc.UB, "float16")
    out = TensorRegion(out_storage_key, (0,), (128,), MemLoc.UB, "float16")
    return Event(
        id=0,
        op_code=TileOpCode.ADD,
        reads=[a],
        writes=[out],
        attrs={"_input_regions": [a], "_output_regions": [out]},
    )


def test_in_place_vec_compute_does_not_reserve():
    evaluator = EventEvaluator(
        cv_group_num=1,
        aiv_lanes_per_group=2,
        cache_mode=CacheMode.RECORD,
        cache_capacities={MemLoc.UB: 1 << 20},
    )
    evaluator._reset_runtime_state()
    # Out-of-place: new buffer -> reserve.
    oop = cache_effect_from_vec(evaluator, _vec_event(out_storage_key="c"))
    assert len(oop.dst_reserve) == 1
    # In-place: output reuses input buffer "a" -> no reserve.
    inplace = cache_effect_from_vec(evaluator, _vec_event(out_storage_key="a"))
    assert inplace.dst_reserve == []


# --------------------------------------------------------------------------- #
# Phase 4: subtask-level cache gating (advisory; livelock-safe)
# --------------------------------------------------------------------------- #
# b_ub is written by the add and never read -> live-out; a_ub is read by the
# add, so its write is consumed internally (not live-out).
@T.prim_func
def _ub_liveout(A: T.Tensor((1024,), "float16")):
    with T.task("p", grid=(1,), core_type="AIV") as bid:
        a_ub = T.alloc.ub((128,), "float16")
        b_ub = T.alloc.ub((128,), "float16")
        T.copy(A[bid], a_ub)
        b_ub = T.compute.add(a_ub, a_ub)


def _liveout_subtask():
    module = dsl_to_mir(_ub_liveout)
    graph = SubTaskGraph.from_func(module.funcs[0], cv_group_num=1, aiv_lanes_per_group=2)
    return graph.subtasks[0]


def test_enforce_schedule_falls_back_instead_of_livelocking_when_all_deferred():
    # When every ready subtask is cache-deferred, the scheduler must still pick
    # one (advisory gate) rather than raise a false "no ready task" error.
    result = _run(_ub_liveout, CacheMode.ENFORCE, {MemLoc.UB: 512})
    assert result.latency > 0
