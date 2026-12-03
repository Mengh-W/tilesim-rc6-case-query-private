# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Typed hardware targets and their resolved runtime representation."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from core.arch.config import ArcConfig
from core.arch.config_paths import builtin_arch_config_path, resolve_arch_config_path
from core.arch.loader import load_arch_config
from core.arch.names import ArchFamily, ArchName


@dataclass(frozen=True)
class BuiltinHardwareTarget:
    """Select a bundled architecture without accepting an arbitrary string."""

    arch: ArchName
    aic_core_num: int | None = None
    aiv_core_num: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.arch, ArchName):
            raise TypeError("BuiltinHardwareTarget.arch must be an ArchName")
        for name in ("aic_core_num", "aiv_core_num"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{name} must be an int or None")
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive, got {value}")


@dataclass(frozen=True)
class CustomHardwareTarget:
    """Select an explicitly named custom YAML architecture configuration."""

    config_path: Path
    aic_core_num: int | None = None
    aiv_core_num: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "config_path", Path(self.config_path))
        for name in ("aic_core_num", "aiv_core_num"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise TypeError(f"{name} must be an int or None")
            if value is not None and value < 1:
                raise ValueError(f"{name} must be positive, got {value}")


HardwareTarget: TypeAlias = BuiltinHardwareTarget | CustomHardwareTarget


@dataclass(frozen=True)
class ResolvedHardware:
    """Canonical hardware information consumed by planning and evaluation."""

    target: HardwareTarget
    arch: ArchName | None
    family: ArchFamily
    config_path: Path
    config: ArcConfig
    aic_core_num: int
    aiv_core_num: int


def resolve_hardware(
    target: HardwareTarget,
) -> ResolvedHardware:
    """Resolve a typed hardware target, including its active core counts."""

    if not isinstance(target, (BuiltinHardwareTarget, CustomHardwareTarget)):
        raise TypeError(
            "target must be a BuiltinHardwareTarget or CustomHardwareTarget"
        )
    if isinstance(target, BuiltinHardwareTarget):
        config_path = builtin_arch_config_path(target.arch).resolve()
        arch = target.arch
    else:
        config_path = resolve_arch_config_path(target.config_path)
        arch = None

    config = load_arch_config(config_path)
    if arch is not None and config.spec_name != arch.value:
        raise ValueError(
            f"built-in architecture {arch.value!r} has mismatched spec_name {config.spec_name!r}"
        )
    if arch is None:
        try:
            arch = ArchName.from_value(config.spec_name)
        except ValueError:
            pass

    resolved = ResolvedHardware(
        target=target,
        arch=arch,
        family=config.arch_family,
        config_path=config_path,
        config=config,
        aic_core_num=(
            config.core_config.cube_core_num
            if target.aic_core_num is None
            else target.aic_core_num
        ),
        aiv_core_num=(
            config.core_config.vec_core_num
            if target.aiv_core_num is None
            else target.aiv_core_num
        ),
    )
    return resolved


__all__ = [
    "BuiltinHardwareTarget",
    "CustomHardwareTarget",
    "HardwareTarget",
    "ResolvedHardware",
    "resolve_hardware",
]
