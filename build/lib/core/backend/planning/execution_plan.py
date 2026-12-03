# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""定义 planner 输出、供 evaluator 消费的静态执行计划。"""
from __future__ import annotations

from dataclasses import dataclass, field

from core.backend.planning.core_mapping import CoreBinding


@dataclass(frozen=True)
class PlacementPlan:
    """保存 subtask 到 core binding 的具体 placement。"""

    bindings: dict[str, CoreBinding] = field(default_factory=dict)


@dataclass(frozen=True)
class OrderingPlan:
    """保存 planner 产出的 subtask 发射顺序。"""

    subtask_order: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExecutionPlan:
    """处理 `ExecutionPlan` 的职责。"""

    placement: PlacementPlan = field(default_factory=PlacementPlan)
    ordering: OrderingPlan = field(default_factory=OrderingPlan)
    metadata: dict = field(default_factory=dict)
