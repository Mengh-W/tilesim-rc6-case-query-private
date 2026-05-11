# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from dataclasses import dataclass, field

from core.backend.backend_entity.backend_logistic import OpEntity, SubTaskEntity, VFEntity
from core.common.entity import CoreUnit


@dataclass
class ScheduledOp:
    """Wrap a schedulable backend entity with scheduling metadata."""

    # Original op
    op: OpEntity | VFEntity

    # Owning SubTask
    sub_task: SubTaskEntity

    # ===== Built by Phase 1 =====
    predecessors: list['ScheduledOp'] = field(default_factory=list)

    # ===== Computed by Phase 2 =====
    start_time: float = 0.0
    end_time: float = 0.0
    duration: float = 0.0
    core_units: list[CoreUnit] = field(default_factory=list)
