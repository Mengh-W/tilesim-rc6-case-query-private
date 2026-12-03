# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Architecture configuration facade."""

from core.arch.config import ArcConfig
from core.arch.loader import load_arc_config, load_arch_config
from core.arch.names import ArchFamily, ArchName
from core.arch.config_paths import builtin_arch_config_path, builtin_arch_names, resolve_arch_config_path
from core.arch.target import (
    BuiltinHardwareTarget,
    CustomHardwareTarget,
    HardwareTarget,
    ResolvedHardware,
    resolve_hardware,
)

__all__ = [
    "ArcConfig",
    "ArchFamily",
    "ArchName",
    "BuiltinHardwareTarget",
    "CustomHardwareTarget",
    "HardwareTarget",
    "ResolvedHardware",
    "builtin_arch_config_path",
    "builtin_arch_names",
    "load_arc_config",
    "load_arch_config",
    "resolve_hardware",
    "resolve_arch_config_path",
]
