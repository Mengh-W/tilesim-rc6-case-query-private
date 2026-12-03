# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 core 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, TypeAlias

from core.frontend.ir.mir.effects import Effect
from core.frontend.ir.mir.scalar import ScalarAssign, ScalarSnapshot, ScalarCarry, WhileControl


ExprLike = int | float | bool | str | Any


@dataclass(frozen=True)
class SourceLoc:
    """处理 `SourceLoc` 的职责。"""
    file: str | None = None
    line: int | None = None
    column: int | None = None


@dataclass
class Value:
    """处理 `Value` 的职责。"""
    name: str
    type: Any = None
    origin_name: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """初始化派生状态。"""
        if self.origin_name is None:
            self.origin_name = self.name


@dataclass(frozen=True)
class Symbol:
    """处理 `Symbol` 的职责。"""
    name: str
    type: str = "index"
    constraints: tuple[str, ...] = ()
    source: str | None = None


@dataclass(frozen=True)
class IndexVar:
    """处理 `IndexVar` 的职责。"""
    name: str
    range: ExprLike | None = None


@dataclass
class MirOp:
    """处理 `MirOp` 的职责。"""
    op: str
    inputs: list[Value] = field(default_factory=list)
    outputs: list[Value] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    effects: list[Effect] = field(default_factory=list)
    loc: SourceLoc | None = None
    scalar_effect: ScalarAssign | ScalarSnapshot | None = None

    def __post_init__(self):
        if self.scalar_effect is not None and not isinstance(self.scalar_effect, (ScalarAssign, ScalarSnapshot)):
            raise TypeError("MirOp.scalar_effect requires ScalarAssign or ScalarSnapshot")


@dataclass
class TaskOp:
    """处理 `TaskOp` 的职责。"""
    name: str
    indices: list[IndexVar]
    ranges: list[ExprLike]
    body: list[MirNode] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    loc: SourceLoc | None = None


@dataclass
class ForOp:
    """处理 `ForOp` 的职责。"""
    index: IndexVar
    start: ExprLike
    end: ExprLike
    step: ExprLike = 1
    body: list[MirNode] = field(default_factory=list)
    iter_args: dict[str, Value] = field(default_factory=dict)
    attrs: dict[str, Any] = field(default_factory=dict)
    loc: SourceLoc | None = None
    scalar_carries: tuple[ScalarCarry, ...] = ()

    def __post_init__(self):
        if not isinstance(self.scalar_carries, (tuple, list)) or any(
            not isinstance(item, ScalarCarry) for item in self.scalar_carries
        ):
            raise TypeError("ForOp.scalar_carries requires ScalarCarry entries")
        names = [item.name for item in self.scalar_carries]
        results = [item.result for item in self.scalar_carries]
        if len(set(names)) != len(names) or len(set(results)) != len(results):
            raise ValueError("ForOp scalar carry names and results must be distinct")
        if self.index.name in names:
            raise ValueError("ForOp scalar carry must not shadow the induction variable")


@dataclass
class WhileOp(ForOp):
    """Condition-driven scalar loop with explicit before/after bindings.

    The ForOp base preserves structural traversal compatibility; bounds are
    unused for execution. Slices must update control.before_count explicitly.
    """
    control: WhileControl | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.scalar_carries:
            raise ValueError("WhileOp carries must be expressed through WhileControl")
        if not isinstance(self.control, WhileControl) or self.control.before_count > len(self.body):
            raise ValueError("WhileOp requires a valid body split and typed control")


@dataclass
class IfOp:
    """处理 `IfOp` 的职责。"""
    condition: ExprLike
    then_body: list[MirNode] = field(default_factory=list)
    else_body: list[MirNode] = field(default_factory=list)
    results: list[Value] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    loc: SourceLoc | None = None


@dataclass
class FuncOp:
    """处理 `FuncOp` 的职责。"""
    name: str
    args: list[Value] = field(default_factory=list)
    symbols: list[Symbol] = field(default_factory=list)
    body: list[MirNode] = field(default_factory=list)
    channels: list[Any] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


@dataclass
class Module:
    """处理 `Module` 的职责。"""
    funcs: list[FuncOp] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)


MirNode: TypeAlias = MirOp | TaskOp | ForOp | IfOp
