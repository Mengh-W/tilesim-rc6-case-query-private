# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass, field

from core.common.backend_config import MutexComponents
from core.common.entity import CoreUnit
from core.backend.engineering_costmodel.evaluation.by_predecessor_pipeline.scheduled_op import ScheduledOp


@dataclass
class CoreUnitPipeKey:
    """Identifies a specific pipe on a specific core."""
    raw_key: CoreUnit | str
    core_idx: int = 0

    def __hash__(self):
        return hash((self.raw_key, self.core_idx))

    def __eq__(self, other):
        if not isinstance(other, CoreUnitPipeKey):
            return NotImplemented
        return self.raw_key == other.raw_key and self.core_idx == other.core_idx


class PipeTracker:
    """Track the last op on each CoreUnit pipe.

    Mutex handling is done internally — ``get_predecessors`` returns the latest
    op in the mutex group as a single predecessor per pipe, so the external
    predecessor model never sees mutex details.
    """

    def __init__(self, mutex_config: MutexComponents):
        # CoreUnitPipeKey -> ScheduledOp
        self._last_op: dict[CoreUnitPipeKey, ScheduledOp] = {}
        self._mutex_config = mutex_config

    def get_predecessors(self, units: list[CoreUnit],
                         core_idx: int) -> list[ScheduledOp]:
        """Get pipe predecessors with mutex merge (at most one per pipe)."""
        preds: list[ScheduledOp] = []
        for unit in units:
            pred = self._get_last_op_in_mutex_group(unit, core_idx)
            if pred is not None:
                preds.append(pred)
        return preds

    def update(self, units: list[CoreUnit | str],
               core_idx: int, sop: ScheduledOp):
        """Update the last op on each unit's pipe."""
        for unit in units:
            if isinstance(unit, CoreUnit):
                key = CoreUnitPipeKey(unit, core_idx)
                self._last_op[key] = sop

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _get_last_op_in_mutex_group(self, unit: CoreUnit,
                                     core_idx: int) -> ScheduledOp | None:
        """Return the latest-finishing op among the unit and its mutex partners."""
        key = CoreUnitPipeKey(unit, core_idx)
        best = self._last_op.get(key)
        best_time = best.end_time if best else -1.0

        for mutex_unit in self._mutex_config.get_mutex(unit):
            mutex_key = CoreUnitPipeKey(mutex_unit, core_idx)
            mutex_op = self._last_op.get(mutex_key)
            if mutex_op is not None and mutex_op.end_time > best_time:
                best = mutex_op
                best_time = mutex_op.end_time

        return best
