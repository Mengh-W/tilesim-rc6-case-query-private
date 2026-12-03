# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode


@dataclass(frozen=True)
class LogicalTensor:
    name: str
    shape: list[int]
    dtype: DType
    mem_loc: MemLoc = MemLoc.GM
    raw_name: str | None = None
    raw_shape: list[int] | None = None
    offset: list[Any] | None = None
    is_func_arg: bool = False


@dataclass
class LogicalOp:
    name: str
    op_code: TileOpCode
    inputs: list[LogicalTensor] = field(default_factory=list)
    outputs: list[LogicalTensor] = field(default_factory=list)
    attrs: dict[str, Any] = field(default_factory=dict)
    task_name: str | None = None
    core_type: str | None = None


@dataclass
class LogicalOpGraph:
    name: str
    inputs: dict[str, LogicalTensor] = field(default_factory=dict)
    outputs: dict[str, LogicalTensor] = field(default_factory=dict)
    tensors: dict[str, LogicalTensor] = field(default_factory=dict)
    ops: list[LogicalOp] = field(default_factory=list)
