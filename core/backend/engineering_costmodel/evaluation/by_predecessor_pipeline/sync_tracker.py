# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.backend.backend_entity.backend_logistic import SubTaskEntity
from core.common.entity import CoreUnit
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.pipe_tracker import PipeTracker, CoreUnitPipeKey
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp


class SyncTracker:
    """Track barrier and set/wait predecessor relationships.

    All synchronisation semantics are translated into predecessor ops:
    the eval core never needs to understand *why* it waits.
    """

    def __init__(self):
        # ----- pipe_barrier (pop semantics) -----
        # CoreUnitPipeKey -> barrier-point ScheduledOp
        self._barrier_points: dict[CoreUnitPipeKey, ScheduledOp] = {}

        # ----- intra-core set/wait -----
        # (flag_id, core_idx) -> SET_FLAG ScheduledOp
        self._flag_set_ops: dict[tuple[str, int], ScheduledOp] = {}

        # ----- cross-core sync_block -----
        # (flag_id, CoreUnitPipeKey) -> SET_FLAG ScheduledOp
        self._block_set_ops: dict[tuple[str, CoreUnitPipeKey], ScheduledOp] = {}

    # ------------------------------------------------------------------
    # Barrier
    # ------------------------------------------------------------------

    def process_barrier(self, barrier_unit: CoreUnit,
                        core_idx: int, sop: ScheduledOp,
                        pipe_tracker: PipeTracker):
        """Record a barrier point. Its predecessors = current pipe last-op."""
        pipe_preds = pipe_tracker.get_predecessors([barrier_unit], core_idx)
        sop.predecessors.extend(pipe_preds)

        key = CoreUnitPipeKey(barrier_unit, core_idx)
        self._barrier_points[key] = sop

    def pop_barrier_predecessor(self, unit: CoreUnit,
                                core_idx: int) -> ScheduledOp | None:
        """Consume and return the barrier predecessor (one-shot)."""
        key = CoreUnitPipeKey(unit, core_idx)
        return self._barrier_points.pop(key, None)

    # ------------------------------------------------------------------
    # SET_FLAG
    # ------------------------------------------------------------------

    def process_set_flag(self, flag_id: str, src_unit: CoreUnit,
                         core_idx: int, sop: ScheduledOp):
        if flag_id.startswith("block_"):
            key = (flag_id, CoreUnitPipeKey(src_unit, core_idx))
            self._block_set_ops[key] = sop
        else:
            self._flag_set_ops[(flag_id, core_idx)] = sop

    # ------------------------------------------------------------------
    # WAIT_FLAG
    # ------------------------------------------------------------------

    def get_wait_predecessor(self, flag_id: str, src_unit: CoreUnit,
                             core_idx: int,
                             current_sub_task: SubTaskEntity) -> ScheduledOp | None:
        if flag_id.startswith("block_"):
            for (fid, pipe_key), sop in self._block_set_ops.items():
                if fid == flag_id and pipe_key.raw_key == src_unit:
                    return sop
            return None
        else:
            return self._flag_set_ops.get((flag_id, core_idx))

    # ------------------------------------------------------------------
    # Iterative convergence support
    # ------------------------------------------------------------------

    def get_block_snapshot(self) -> dict:
        return {k: v.end_time for k, v in self._block_set_ops.items()}

    def is_converged(self, prev_snapshot: dict, tolerance: float = 1e-6) -> bool:
        current = self.get_block_snapshot()
        if set(current.keys()) != set(prev_snapshot.keys()):
            return False
        return all(abs(current[k] - prev_snapshot[k]) < tolerance for k in current)

    def reset_for_iteration(self):
        """Reset pipe-related state; keep cross-core block info across iterations."""
        self._barrier_points.clear()
        self._flag_set_ops.clear()
        # _block_set_ops is intentionally preserved
