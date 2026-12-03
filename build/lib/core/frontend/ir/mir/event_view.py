# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 event_view 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import TensorRegion


class PredecessorKind(Enum):
    """处理 `PredecessorKind` 的职责。"""
    RESOURCE = "resource"
    ISSUE = "issue"  # predecessor start, not completion (experimental COPY pipeline)
    RAW = "raw"
    WAR = "war"
    WAW = "waw"
    SYNC = "sync"
    PIPELINE = "pipeline"
    TASK_ORDER = "task_order"


@dataclass(frozen=True)
class ResourceId:
    """处理 `ResourceId` 的职责。"""

    unit: CoreUnit
    cv_group: int | None = None
    lane: int | None = None
    physical_core: int | None = None

    def __post_init__(self):
        """初始化派生状态。"""
        if self.lane is not None and self.lane < 0:
            raise ValueError("ResourceId lane must be non-negative")


@dataclass(frozen=True)
class Predecessor:
    """处理 `Predecessor` 的职责。"""
    event_id: int
    kind: PredecessorKind
    reason: str | None = None


@dataclass
class Event:
    """处理 `Event` 的职责。"""
    id: int
    op_code: TileOpCode
    resource: ResourceId | None = None
    task_id: str | None = None
    subtask_id: str | None = None
    reads: list[TensorRegion] = field(default_factory=list)
    writes: list[TensorRegion] = field(default_factory=list)
    duration_model_key: str | None = None
    predecessors: list[Predecessor] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)

    def add_predecessor(self, event_id: int, kind: PredecessorKind, reason: str | None = None):
        """添加predecessor相关内容。"""
        self.predecessors.append(Predecessor(event_id, kind, reason))


@dataclass(frozen=True)
class EventTiming:
    """处理 `EventTiming` 的职责。"""

    event_id: int
    start: float
    end: float
    duration: float

