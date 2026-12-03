# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Public architecture config API."""

from core.arch import (
    ArchFamily,
    ArchName,
    BuiltinHardwareTarget,
    CustomHardwareTarget,
    builtin_arch_config_path,
    builtin_arch_names,
    load_arch_config,
    resolve_arch_config_path,
)

__all__ = [
    "ArchFamily",
    "ArchName",
    "BuiltinHardwareTarget",
    "CustomHardwareTarget",
    "builtin_arch_config_path",
    "builtin_arch_names",
    "load_arch_config",
    "resolve_arch_config_path",
]
