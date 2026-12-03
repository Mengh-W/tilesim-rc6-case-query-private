# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 effects 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from core.common.entity import DType, MemLoc


ExprLike = int | float | bool | str | Any


class EffectKind(Enum):
    """处理 `EffectKind` 的职责。"""
    READ = "read"
    WRITE = "write"
    READ_WRITE = "read_write"


@dataclass(frozen=True)
class TensorRegion:
    """处理 `TensorRegion` 的职责。"""

    base: str
    offsets: tuple[ExprLike, ...]
    sizes: tuple[ExprLike, ...]
    mem_loc: MemLoc
    dtype: DType | str
    layout: str | None = None
    alias_set: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """初始化派生状态。"""
        if len(self.offsets) != len(self.sizes):
            raise ValueError("TensorRegion offsets and sizes must have the same rank")

    @property
    def rank(self) -> int:
        """处理 `rank` 的职责。"""
        return len(self.offsets)

    @property
    def storage_key(self) -> str:
        """处理 `storage_key` 的职责。"""
        return self.alias_set or self.base

    def may_overlap(self, other: "TensorRegion") -> bool:
        """处理 `may_overlap` 的职责。"""
        if self.storage_key != other.storage_key:
            return False
        if self.rank != other.rank:
            return True

        for offset_a, size_a, offset_b, size_b in zip(self.offsets, self.sizes, other.offsets, other.sizes):
            if not all(isinstance(v, int) for v in [offset_a, size_a, offset_b, size_b]):
                return True
            end_a = offset_a + size_a
            end_b = offset_b + size_b
            if end_a <= offset_b or end_b <= offset_a:
                return False
        return True


@dataclass(frozen=True)
class Effect:
    """处理 `Effect` 的职责。"""
    kind: EffectKind
    region: TensorRegion

    @staticmethod
    def read(region: TensorRegion) -> "Effect":
        """处理 `read` 的职责。"""
        return Effect(EffectKind.READ, region)

    @staticmethod
    def write(region: TensorRegion) -> "Effect":
        """处理 `write` 的职责。"""
        return Effect(EffectKind.WRITE, region)

    @staticmethod
    def read_write(region: TensorRegion) -> "Effect":
        """处理 `read_write` 的职责。"""
        return Effect(EffectKind.READ_WRITE, region)

    @property
    def reads(self) -> bool:
        """处理 `reads` 的职责。"""
        return self.kind in {EffectKind.READ, EffectKind.READ_WRITE}

    @property
    def writes(self) -> bool:
        """处理 `writes` 的职责。"""
        return self.kind in {EffectKind.WRITE, EffectKind.READ_WRITE}

