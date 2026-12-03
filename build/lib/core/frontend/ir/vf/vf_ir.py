# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias, Union

from core.common.vinst import VInst
from core.common.entity import VfMembarType, VfMemoryAccess
from core.frontend.ir.mir.core import Value

ExprLike = int | float | bool | str


@dataclass
class VfInstOp:
    """Structured instruction with explicit ordered input/output lists.

    Value.attrs.storage="PredicateRegister", dtype="bool" declares a predicate.
    Its producer writes dst; consumers reference that name in src. VFSim derives
    definition versions and dependencies. Multiple destinations are supported.
    """

    inst: VInst
    src: list[Value] = field(default_factory=list)
    dst: list[Value] = field(default_factory=list)
    config: dict | None = None
    memory_accesses: tuple[VfMemoryAccess, ...] = ()


@dataclass
class VfLoopOp:
    """处理 `VfLoopOp` 的职责。"""

    count: ExprLike
    unroll: int = 1
    body: list["VfNode"] = field(default_factory=list)
    name: str | None = None


@dataclass(frozen=True)
class VfMembarOp:
    """A VF-local memory barrier, distinct from task/pipeline barriers."""
    barrier: VfMembarType = VfMembarType.VST_VLD

    def __post_init__(self):
        if not isinstance(self.barrier, VfMembarType):
            raise TypeError("VF membar requires a VfMembarType")


VfNode: TypeAlias = Union[VfInstOp, VfLoopOp, VfMembarOp]


@dataclass
class VfSegment:
    """处理 `VfSegment` 的职责。"""

    body: list[VfNode] = field(default_factory=list)
    config: dict | None = None
