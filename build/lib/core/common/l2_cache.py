# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Additive L2 counters shared by evaluation and public results."""
from __future__ import annotations
from dataclasses import dataclass


@dataclass
class L2Statistics:
    read_access_bytes: float = 0.0
    read_hit_bytes: float = 0.0
    write_access_bytes: float = 0.0
    write_hit_bytes: float = 0.0

    def add(self, other: L2Statistics):
        for key in self.__dataclass_fields__:
            setattr(self, key, getattr(self, key) + getattr(other, key))

    @property
    def hit_rate(self):
        return self.read_hit_bytes / self.read_access_bytes if self.read_access_bytes else 0.0

    def to_dict(self):
        return {**vars(self), "read_miss_bytes": self.read_access_bytes - self.read_hit_bytes,
                "read_hit_rate": self.hit_rate}
