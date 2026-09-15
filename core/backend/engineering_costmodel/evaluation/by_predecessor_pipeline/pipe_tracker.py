# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass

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

    Each queried pipe waits for the last op on itself and every directly
    declared mutex partner on the same core. Phase 1 has no timing values;
    retaining these frontiers also handles non-transitive mutex relations.
    """

    def __init__(self, mutex_config: MutexComponents):
        # CoreUnitPipeKey -> ScheduledOp
        self._last_op: dict[CoreUnitPipeKey, ScheduledOp] = {}
        self._mutex_config = mutex_config

    def get_predecessors(self, units: list[CoreUnit],
                         core_idx: int) -> list[ScheduledOp]:
        """Return identity-deduplicated frontiers, independent of timing."""
        preds: list[ScheduledOp] = []
        seen: set[int] = set()
        for unit in units:
            for partner in [unit, *self._mutex_config.get_mutex(unit)]:
                pred = self._last_op.get(CoreUnitPipeKey(partner, core_idx))
                if pred is not None and id(pred) not in seen:
                    seen.add(id(pred))
                    preds.append(pred)
        return preds

    def update(self, units: list[CoreUnit | str],
               core_idx: int, sop: ScheduledOp):
        """Update the last op on each unit's pipe."""
        for unit in units:
            if isinstance(unit, CoreUnit):
                key = CoreUnitPipeKey(unit, core_idx)
                self._last_op[key] = sop
