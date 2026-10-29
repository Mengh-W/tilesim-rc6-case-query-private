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
