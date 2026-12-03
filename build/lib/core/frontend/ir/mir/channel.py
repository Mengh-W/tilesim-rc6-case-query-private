# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 channel 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class ChannelMode(Enum):
    """处理 `ChannelMode` 的职责。"""
    FIFO = "fifo"
    BROADCAST = "broadcast"


@dataclass(frozen=True)
class ChannelDef:
    """处理 `ChannelDef` 的职责。"""
    name: str
    mode: ChannelMode = ChannelMode.FIFO
    capacity: int = 1
    fanout: int = 1
    producers: int = 1
    bind: str = "same_cv_group"
    attrs: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        """初始化派生状态。"""
        if self.capacity <= 0:
            raise ValueError("Channel capacity must be positive")
        if self.fanout <= 0:
            raise ValueError("Channel fanout must be positive")
        if self.producers <= 0:
            raise ValueError("Channel producers must be positive")
        if self.mode == ChannelMode.FIFO and self.fanout != 1:
            raise ValueError("FIFO channel fanout must be 1")
        ordered_tokens = self.attrs.get("ordered_tokens", False)
        if type(ordered_tokens) is not bool:
            raise ValueError("pipe ordered_tokens must be a boolean")
        if ordered_tokens and not self.attrs.get("fixed_slots"):
            raise ValueError("ordered_tokens requires fixed_slots=True")

    def validate_stage(self, stage: int) -> None:
        if type(stage) is not int or stage < 0:
            raise ValueError("pipe stage must be a nonnegative integer")
        if stage and (not self.attrs.get("fixed_slots") or self.mode != ChannelMode.FIFO or self.producers != 1):
            raise ValueError("multiple stages require a single-producer fixed-slot QueuePipe")

    def validate_push_fanout(self, fanout: Any, *, allow_expr: bool = False) -> None:
        if self.mode != ChannelMode.BROADCAST:
            raise ValueError("push fanout requires a BroadcastPipe")
        if allow_expr and isinstance(fanout, str):
            return
        if type(fanout) is not int or not 1 <= fanout <= self.fanout:
            raise ValueError(f"push fanout must be an integer in [1, {self.fanout}], got {fanout!r}")
