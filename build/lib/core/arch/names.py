# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Architecture names exposed by TileSim public-facing APIs."""

from enum import Enum


class ArchName(str, Enum):
    """Known architecture names.

    Values match directory/config names under ``core/config/arc_config`` so
    users can pass either the enum or the historical string name.
    """

    N910B1 = "910B1"
    N910B3 = "910B3"
    N910B4 = "910B4"
    N910B4_1 = "910B4-1"
    N950PR_9579 = "950PR_9579"
    N950PR_9599 = "950PR_9599"
    N950DT_9582 = "950DT_9582"

    @classmethod
    def from_value(cls, value: "ArchName | str") -> "ArchName":
        """Normalize enum, enum name, or config value to ``ArchName``."""

        if isinstance(value, cls):
            return value

        if not isinstance(value, str):
            raise TypeError(f"arch name must be ArchName or str, got {type(value).__name__}")

        text = value.strip()
        for item in cls:
            if text == item.value or text == item.name:
                return item

        lowered = text.lower()
        for item in cls:
            if lowered == item.value.lower() or lowered == item.name.lower():
                return item

        raise ValueError(f"unknown architecture name: {value!r}")


class ArchFamily(str, Enum):
    """Operator implementation family exposed by an architecture config."""

    A2_A3 = "a2a3"
    A5 = "a5"

    @classmethod
    def from_value(cls, value: "ArchFamily | str") -> "ArchFamily":
        if isinstance(value, cls):
            return value
        if not isinstance(value, str):
            raise TypeError(f"arch family must be ArchFamily or str, got {type(value).__name__}")

        text = value.strip().lower()
        for item in cls:
            if text in {item.value.lower(), item.name.lower()}:
                return item
        raise ValueError(f"unknown architecture family: {value!r}")
