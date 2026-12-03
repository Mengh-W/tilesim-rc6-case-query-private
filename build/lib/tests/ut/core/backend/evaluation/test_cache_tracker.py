# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Unit tests for the CacheTracker (capacity state machine, time-aware occupancy)."""
from __future__ import annotations

import pytest

from core.common.entity import MemLoc
from core.backend.evaluation.cache_tracker import (
    CacheId,
    CacheMode,
    CacheTracker,
)


def _l1(cid_cv=0) -> CacheId:
    return CacheId(mem_loc=MemLoc.L1, cv_group=cid_cv, physical_core=cid_cv)


def _ub(lane=0) -> CacheId:
    return CacheId(mem_loc=MemLoc.UB, cv_group=0, lane=lane, physical_core=0)


# --------------------------------------------------------------------------- #
# capacity lookup
# --------------------------------------------------------------------------- #
def test_capacity_for_constrained_gm_and_l2_unbounded():
    tracker = CacheTracker({MemLoc.L1: 1000, MemLoc.UB: 512}, mode=CacheMode.ENFORCE)
    assert tracker.capacity_for(_l1()) == 1000
    assert tracker.capacity_for(_ub()) == 512
    assert tracker.capacity_for(CacheId(mem_loc=MemLoc.GM)) == float("inf")
    assert tracker.capacity_for(CacheId(mem_loc=MemLoc.L2)) == float("inf")  # record-only v1


def test_can_reserve_respects_capacity():
    tracker = CacheTracker({MemLoc.L1: 1000}, mode=CacheMode.ENFORCE)
    cid = _l1()
    assert tracker.can_reserve(cid, 600, 0.0)
    tracker.reserve(("L1", "tile_a"), cid, 600, event_id=0, at=0.0)
    assert tracker.occupancy_at(cid, 0.0) == 600
    assert not tracker.can_reserve(cid, 500, 0.0)  # 600 + 500 > 1000
    assert tracker.can_reserve(cid, 400, 0.0)      # 600 + 400 <= 1000


def test_gm_and_l2_reserve_is_noop():
    tracker = CacheTracker({}, mode=CacheMode.ENFORCE)
    gm = CacheId(mem_loc=MemLoc.GM)
    tracker.reserve(("GM", "x"), gm, 999_999, event_id=0, at=0.0)
    assert tracker.occupancy_at(gm, 0.0) == 0
    assert tracker.reserve_count == 0  # non-constrained reserves are not tracked


# --------------------------------------------------------------------------- #
# time-aware occupancy + releases
# --------------------------------------------------------------------------- #
def test_release_schedules_free_at_release_time():
    tracker = CacheTracker({MemLoc.L1: 1000}, mode=CacheMode.ENFORCE)
    cid = _l1()
    tracker.reserve(("L1", "tile_a"), cid, 600, event_id=0, at=0.0)
    tracker.release(("L1", "tile_a"), at=4.0, event_id=1)
    # Before the release time the entry still occupies; at/after it is free.
    assert tracker.occupancy_at(cid, 3.0) == 600
    assert tracker.occupancy_at(cid, 4.0) == 0
    assert tracker.next_release_time(cid, after=0.0) == 4.0


def test_next_release_time_none_when_no_scheduled_release():
    tracker = CacheTracker({MemLoc.L1: 1000}, mode=CacheMode.ENFORCE)
    cid = _l1()
    tracker.reserve(("L1", "tile_a"), cid, 600, event_id=0, at=0.0)
    # Entry exists but its release has not been scheduled.
    assert tracker.next_release_time(cid, after=0.0) is None


def test_commit_changes_state_but_not_footprint():
    tracker = CacheTracker({MemLoc.L1: 1000}, mode=CacheMode.RECORD)
    cid = _l1()
    tracker.reserve(("L1", "tile_a"), cid, 300, event_id=0, at=0.0)
    tracker.commit(("L1", "tile_a"), at=0.0)
    entry = tracker.entries[("L1", "tile_a")]
    assert entry.state == "live"
    assert tracker.occupancy_at(cid, 0.0) == 300  # still occupies until released


# --------------------------------------------------------------------------- #
# stats / output
# --------------------------------------------------------------------------- #
def test_summary_and_timeline_track_actions_and_peak():
    tracker = CacheTracker({MemLoc.L1: 1000, MemLoc.UB: 512}, mode=CacheMode.RECORD)
    l1, ub = _l1(), _ub()
    tracker.reserve(("L1", "a"), l1, 600, event_id=0, at=0.0)
    tracker.reserve(("UB", "b"), ub, 200, event_id=1, at=1.0)
    tracker.release(("L1", "a"), at=5.0, event_id=2)

    summary = tracker.summary()
    assert summary["mode"] == "record"
    assert summary["reserve_count"] == 2
    assert summary["release_count"] == 1
    assert summary["peak_used_by_cache"]["L1:cv0:core0"] == 600
    assert summary["peak_used_by_cache"]["UB:cv0:lane0:core0"] == 200

    actions = tracker.timeline()
    kinds = [a["action"] for a in actions]
    assert kinds == ["reserve", "reserve", "release"]
    assert actions[-1]["mem_loc"] == "L1"


def test_record_wait_accumulates_per_cache():
    tracker = CacheTracker({MemLoc.L1: 1000}, mode=CacheMode.ENFORCE)
    cid = _l1()
    tracker.record_wait(cid, 2.5)
    tracker.record_wait(cid, 1.0)
    assert tracker.summary()["wait_time_by_cache"]["L1:cv0:core0"] == pytest.approx(3.5)


def test_distinct_slice_keys_both_count_toward_occupancy():
    # Two slices of the same buffer carry distinct keys (offsets differ); both
    # must be counted, not collapsed into one entry.
    tracker = CacheTracker({MemLoc.L1: 1000}, mode=CacheMode.ENFORCE)
    cid = _l1()
    tracker.reserve(("L1", "buf", (0,), (128,)), cid, 400, event_id=0, at=0.0)
    tracker.reserve(("L1", "buf", (128,), (128,)), cid, 400, event_id=1, at=0.0)
    assert tracker.occupancy_at(cid, 0.0) == 800
    assert tracker.summary()["peak_used_by_cache"]["L1:cv0:core0"] == 800
