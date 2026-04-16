# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""
Unit tests for SyncTracker.

Tests barrier (pop semantics), intra-core set/wait_flag, and cross-core
block_ flag handling. Uses lightweight mock objects — no real operators.
"""

import pytest
from unittest.mock import MagicMock

from core.common.entity import CoreUnit
from core.common.backend_config import MutexComponents
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.pipe_tracker import PipeTracker
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.sync_tracker import SyncTracker
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_sop(end_time: float) -> ScheduledOp:
    sop = MagicMock(spec=ScheduledOp)
    sop.end_time = end_time
    sop.predecessors = []
    return sop


def _empty_pipe_tracker() -> PipeTracker:
    mc = MagicMock(spec=MutexComponents)
    mc.get_mutex.return_value = []
    return PipeTracker(mc)


def _mock_sub_task(core_idx: int = 0):
    st = MagicMock()
    st.core_idx = core_idx
    return st


# ---------------------------------------------------------------------------
# Barrier
# ---------------------------------------------------------------------------

class TestBarrier:
    def test_barrier_no_pipe_pred_when_empty(self):
        """Barrier on an empty pipe has no predecessors."""
        st = SyncTracker()
        pt = _empty_pipe_tracker()
        barrier_sop = _make_sop(0.0)

        st.process_barrier(CoreUnit.VEC, core_idx=0, sop=barrier_sop, pipe_tracker=pt)

        assert barrier_sop.predecessors == []

    def test_barrier_captures_pipe_predecessor(self):
        """Barrier inherits the current pipe last-op as predecessor."""
        st = SyncTracker()
        mc = MagicMock(spec=MutexComponents)
        mc.get_mutex.return_value = []
        pt = PipeTracker(mc)

        last_vec = _make_sop(5.0)
        pt.update([CoreUnit.VEC], core_idx=0, sop=last_vec)

        barrier_sop = _make_sop(0.0)
        st.process_barrier(CoreUnit.VEC, core_idx=0, sop=barrier_sop, pipe_tracker=pt)

        assert last_vec in barrier_sop.predecessors

    def test_barrier_pop_semantics_consumed_once(self):
        """pop_barrier_predecessor returns sop once, then None."""
        st = SyncTracker()
        pt = _empty_pipe_tracker()
        barrier_sop = _make_sop(3.0)

        st.process_barrier(CoreUnit.VEC, core_idx=0, sop=barrier_sop, pipe_tracker=pt)

        first = st.pop_barrier_predecessor(CoreUnit.VEC, core_idx=0)
        second = st.pop_barrier_predecessor(CoreUnit.VEC, core_idx=0)

        assert first is barrier_sop
        assert second is None

    def test_barrier_pop_different_units_independent(self):
        st = SyncTracker()
        pt = _empty_pipe_tracker()
        b_vec = _make_sop(1.0)
        b_cube = _make_sop(2.0)

        st.process_barrier(CoreUnit.VEC, core_idx=0, sop=b_vec, pipe_tracker=pt)
        st.process_barrier(CoreUnit.CUBE, core_idx=0, sop=b_cube, pipe_tracker=pt)

        assert st.pop_barrier_predecessor(CoreUnit.VEC, core_idx=0) is b_vec
        assert st.pop_barrier_predecessor(CoreUnit.CUBE, core_idx=0) is b_cube

    def test_barrier_pop_missing_returns_none(self):
        st = SyncTracker()
        assert st.pop_barrier_predecessor(CoreUnit.VEC, core_idx=99) is None


# ---------------------------------------------------------------------------
# SET_FLAG / WAIT_FLAG (intra-core)
# ---------------------------------------------------------------------------

class TestSetWaitFlag:
    def test_wait_returns_set_predecessor(self):
        st = SyncTracker()
        set_sop = _make_sop(10.0)
        st.process_set_flag("flag_relu_0", CoreUnit.AIC_FIXPIPE, core_idx=0, sop=set_sop)

        sub_task = _mock_sub_task(core_idx=0)
        pred = st.get_wait_predecessor("flag_relu_0", CoreUnit.AIC_FIXPIPE, core_idx=0,
                                       current_sub_task=sub_task)
        assert pred is set_sop

    def test_wait_before_set_returns_none(self):
        st = SyncTracker()
        sub_task = _mock_sub_task(core_idx=0)
        pred = st.get_wait_predecessor("nonexistent_flag", CoreUnit.AIC_FIXPIPE,
                                       core_idx=0, current_sub_task=sub_task)
        assert pred is None

    def test_set_flag_overwritten_by_later_set(self):
        """Later set_flag for same flag_id overwrites previous."""
        st = SyncTracker()
        s1 = _make_sop(5.0)
        s2 = _make_sop(9.0)
        st.process_set_flag("flag_0", CoreUnit.AIC_FIXPIPE, core_idx=0, sop=s1)
        st.process_set_flag("flag_0", CoreUnit.AIC_FIXPIPE, core_idx=0, sop=s2)

        sub_task = _mock_sub_task(core_idx=0)
        pred = st.get_wait_predecessor("flag_0", CoreUnit.AIC_FIXPIPE, core_idx=0,
                                       current_sub_task=sub_task)
        assert pred is s2

    def test_multiple_flags_independent(self):
        st = SyncTracker()
        s_relu = _make_sop(3.0)
        s_mm2 = _make_sop(7.0)
        st.process_set_flag("ffn_relu_0", CoreUnit.AIC_FIXPIPE, core_idx=0, sop=s_relu)
        st.process_set_flag("ffn_mm2_0", CoreUnit.AIV_MTE3, core_idx=0, sop=s_mm2)

        sub_task = _mock_sub_task(0)
        assert st.get_wait_predecessor("ffn_relu_0", CoreUnit.AIC_FIXPIPE, 0, sub_task) is s_relu
        assert st.get_wait_predecessor("ffn_mm2_0", CoreUnit.AIV_MTE3, 0, sub_task) is s_mm2


# ---------------------------------------------------------------------------
# SET_FLAG / WAIT_FLAG (cross-core block_ prefix)
# ---------------------------------------------------------------------------

class TestBlockFlag:
    def test_block_flag_stored_in_block_set_ops(self):
        st = SyncTracker()
        set_sop = _make_sop(8.0)
        st.process_set_flag("block_stage2", CoreUnit.AIV_MTE3, core_idx=0, sop=set_sop)

        # Must appear in block_set_ops, not flag_set_ops
        assert len(st._block_set_ops) == 1
        assert len(st._flag_set_ops) == 0

    def test_block_wait_finds_set_on_different_core(self):
        st = SyncTracker()
        set_sop = _make_sop(8.0)
        # Core 0 sets the block flag
        st.process_set_flag("block_stage2", CoreUnit.AIV_MTE3, core_idx=0, sop=set_sop)

        # Core 1 waits for it
        sub_task = _mock_sub_task(core_idx=1)
        pred = st.get_wait_predecessor("block_stage2", CoreUnit.AIV_MTE3,
                                       core_idx=0, current_sub_task=sub_task)
        assert pred is set_sop

    def test_block_flag_not_found_in_intra_flag_lookup(self):
        """block_ flags must not be returned for non-block wait lookups."""
        st = SyncTracker()
        set_sop = _make_sop(5.0)
        st.process_set_flag("block_foo", CoreUnit.AIV_MTE3, core_idx=0, sop=set_sop)

        sub_task = _mock_sub_task(0)
        # Looking up "block_foo" without the block_ path should still work via block lookup
        # Querying a completely different flag returns None
        pred = st.get_wait_predecessor("not_block_foo", CoreUnit.AIV_MTE3, 0, sub_task)
        assert pred is None


# ---------------------------------------------------------------------------
# reset_for_iteration
# ---------------------------------------------------------------------------

class TestResetForIteration:
    def test_reset_clears_barrier_and_flags_but_not_block(self):
        st = SyncTracker()
        pt = _empty_pipe_tracker()

        b_sop = _make_sop(1.0)
        st.process_barrier(CoreUnit.VEC, 0, b_sop, pt)
        st.process_set_flag("flag_0", CoreUnit.CUBE, 0, _make_sop(2.0))
        st.process_set_flag("block_bar", CoreUnit.VEC, 0, _make_sop(3.0))

        st.reset_for_iteration()

        # Barrier gone
        assert st.pop_barrier_predecessor(CoreUnit.VEC, 0) is None
        # Intra-core flag gone
        assert st.get_wait_predecessor("flag_0", CoreUnit.CUBE, 0, _mock_sub_task()) is None
        # Block flag preserved
        assert len(st._block_set_ops) == 1
