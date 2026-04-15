# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""
Unit tests for PipeTracker and CoreUnitPipeKey.

Tests pipe predecessor tracking, mutex group merging, and cross-core isolation.
All tests use lightweight mock ScheduledOps — no real operators or config files.
"""

import pytest
from dataclasses import dataclass, field
from unittest.mock import MagicMock

from core.common.entity import CoreUnit
from core.common.backend_config import MutexComponents
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.pipe_tracker import (
    PipeTracker, CoreUnitPipeKey,
)
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sop(end_time: float) -> ScheduledOp:
    """Create a minimal ScheduledOp with a given end_time."""
    sop = MagicMock(spec=ScheduledOp)
    sop.end_time = end_time
    return sop


def _no_mutex() -> MutexComponents:
    """MutexComponents with no mutex groups."""
    mc = MagicMock(spec=MutexComponents)
    mc.get_mutex.return_value = []
    return mc


def _with_mutex(pairs: list[tuple[CoreUnit, CoreUnit]]) -> MutexComponents:
    """MutexComponents where each pair is mutually exclusive."""
    mapping: dict[CoreUnit, list[CoreUnit]] = {}
    for a, b in pairs:
        mapping.setdefault(a, []).append(b)
        mapping.setdefault(b, []).append(a)

    mc = MagicMock(spec=MutexComponents)
    mc.get_mutex.side_effect = lambda unit: mapping.get(unit, [])
    return mc


# ---------------------------------------------------------------------------
# CoreUnitPipeKey
# ---------------------------------------------------------------------------

class TestCoreUnitPipeKey:
    def test_hash_equality_same(self):
        k1 = CoreUnitPipeKey(CoreUnit.CUBE, 0)
        k2 = CoreUnitPipeKey(CoreUnit.CUBE, 0)
        assert k1 == k2
        assert hash(k1) == hash(k2)

    def test_hash_different_core_idx(self):
        k1 = CoreUnitPipeKey(CoreUnit.CUBE, 0)
        k2 = CoreUnitPipeKey(CoreUnit.CUBE, 1)
        assert k1 != k2
        assert hash(k1) != hash(k2)

    def test_hash_different_unit(self):
        k1 = CoreUnitPipeKey(CoreUnit.CUBE, 0)
        k2 = CoreUnitPipeKey(CoreUnit.VEC, 0)
        assert k1 != k2

    def test_usable_as_dict_key(self):
        d = {}
        k = CoreUnitPipeKey(CoreUnit.AIC_MTE2, 3)
        d[k] = "value"
        assert d[CoreUnitPipeKey(CoreUnit.AIC_MTE2, 3)] == "value"


# ---------------------------------------------------------------------------
# PipeTracker — basic operations
# ---------------------------------------------------------------------------

class TestPipeTrackerBasic:
    def test_empty_tracker_returns_no_predecessors(self):
        pt = PipeTracker(_no_mutex())
        preds = pt.get_predecessors([CoreUnit.CUBE], core_idx=0)
        assert preds == []

    def test_update_then_get(self):
        pt = PipeTracker(_no_mutex())
        sop = _make_sop(1.0)
        pt.update([CoreUnit.CUBE], core_idx=0, sop=sop)
        preds = pt.get_predecessors([CoreUnit.CUBE], core_idx=0)
        assert preds == [sop]

    def test_update_overwrites_previous(self):
        pt = PipeTracker(_no_mutex())
        sop1 = _make_sop(1.0)
        sop2 = _make_sop(2.0)
        pt.update([CoreUnit.CUBE], core_idx=0, sop=sop1)
        pt.update([CoreUnit.CUBE], core_idx=0, sop=sop2)
        preds = pt.get_predecessors([CoreUnit.CUBE], core_idx=0)
        assert preds == [sop2]

    def test_multiple_units_tracked_independently(self):
        pt = PipeTracker(_no_mutex())
        s_cube = _make_sop(1.0)
        s_vec = _make_sop(2.0)
        pt.update([CoreUnit.CUBE], core_idx=0, sop=s_cube)
        pt.update([CoreUnit.VEC], core_idx=0, sop=s_vec)

        preds_cube = pt.get_predecessors([CoreUnit.CUBE], core_idx=0)
        preds_vec = pt.get_predecessors([CoreUnit.VEC], core_idx=0)
        assert preds_cube == [s_cube]
        assert preds_vec == [s_vec]

    def test_different_cores_isolated(self):
        pt = PipeTracker(_no_mutex())
        sop0 = _make_sop(5.0)
        sop1 = _make_sop(3.0)
        pt.update([CoreUnit.CUBE], core_idx=0, sop=sop0)
        pt.update([CoreUnit.CUBE], core_idx=1, sop=sop1)

        assert pt.get_predecessors([CoreUnit.CUBE], core_idx=0) == [sop0]
        assert pt.get_predecessors([CoreUnit.CUBE], core_idx=1) == [sop1]

    def test_query_multiple_units_returns_each(self):
        pt = PipeTracker(_no_mutex())
        s_cube = _make_sop(1.0)
        s_mte2 = _make_sop(2.0)
        pt.update([CoreUnit.CUBE], core_idx=0, sop=s_cube)
        pt.update([CoreUnit.AIC_MTE2], core_idx=0, sop=s_mte2)

        preds = pt.get_predecessors([CoreUnit.CUBE, CoreUnit.AIC_MTE2], core_idx=0)
        assert set(id(p) for p in preds) == {id(s_cube), id(s_mte2)}

    def test_string_unit_in_update_is_ignored(self):
        """update() silently ignores non-CoreUnit values."""
        pt = PipeTracker(_no_mutex())
        sop = _make_sop(1.0)
        pt.update(["not_a_core_unit"], core_idx=0, sop=sop)
        # No entry should be created
        preds = pt.get_predecessors([CoreUnit.CUBE], core_idx=0)
        assert preds == []


# ---------------------------------------------------------------------------
# PipeTracker — mutex merging
# ---------------------------------------------------------------------------

class TestPipeTrackerMutex:
    def test_mutex_returns_latest(self):
        """When two units are mutex, get_predecessors returns the later-finishing one."""
        pt = PipeTracker(_with_mutex([(CoreUnit.AIC_MTE1, CoreUnit.AIC_MTE2)]))
        s_mte1 = _make_sop(3.0)
        s_mte2 = _make_sop(5.0)
        pt.update([CoreUnit.AIC_MTE1], core_idx=0, sop=s_mte1)
        pt.update([CoreUnit.AIC_MTE2], core_idx=0, sop=s_mte2)

        # Querying AIC_MTE1 should return the MTE2 op (later end_time via mutex)
        preds = pt.get_predecessors([CoreUnit.AIC_MTE1], core_idx=0)
        assert len(preds) == 1
        assert preds[0].end_time == 5.0

    def test_mutex_returns_self_if_later(self):
        pt = PipeTracker(_with_mutex([(CoreUnit.AIC_MTE1, CoreUnit.AIC_MTE2)]))
        s_mte1 = _make_sop(7.0)
        s_mte2 = _make_sop(5.0)
        pt.update([CoreUnit.AIC_MTE1], core_idx=0, sop=s_mte1)
        pt.update([CoreUnit.AIC_MTE2], core_idx=0, sop=s_mte2)

        preds = pt.get_predecessors([CoreUnit.AIC_MTE1], core_idx=0)
        assert preds[0].end_time == 7.0

    def test_mutex_does_not_cross_cores(self):
        """Mutex merge must not pull ops from a different core_idx."""
        pt = PipeTracker(_with_mutex([(CoreUnit.AIC_MTE1, CoreUnit.AIC_MTE2)]))
        s0 = _make_sop(1.0)
        s1 = _make_sop(99.0)
        pt.update([CoreUnit.AIC_MTE1], core_idx=0, sop=s0)
        pt.update([CoreUnit.AIC_MTE2], core_idx=1, sop=s1)  # different core

        preds = pt.get_predecessors([CoreUnit.AIC_MTE1], core_idx=0)
        assert len(preds) == 1
        assert preds[0].end_time == 1.0  # s1 on core 1 must not influence core 0
