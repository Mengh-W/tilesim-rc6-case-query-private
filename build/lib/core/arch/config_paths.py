# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Resolve built-in architecture names and user paths to YAML configurations."""

from pathlib import Path

from core.arch.names import ArchName

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCH_CONFIG_ROOT = REPO_ROOT / "core" / "config" / "arc_config"


def builtin_arch_names() -> tuple[ArchName, ...]:
    """Return architectures with bundled YAML configurations."""
    return tuple(ArchName)


def builtin_arch_config_path(arch: ArchName | str) -> Path:
    """Return the bundled YAML path for a known architecture."""
    arch_name = ArchName.from_value(arch)
    config_path = ARCH_CONFIG_ROOT / arch_name.value / f"{arch_name.value}.yaml"
    if not config_path.exists():
        raise FileNotFoundError(f"built-in architecture config not found: {config_path}")
    return config_path


def resolve_arch_config_path(arch: ArchName | str | Path) -> Path:
    """Resolve an architecture enum, name, or path to an existing YAML file."""
    if isinstance(arch, ArchName):
        return builtin_arch_config_path(arch)

    path = Path(arch).expanduser()
    if path.exists():
        return path.resolve()

    candidate = REPO_ROOT / path
    if candidate.exists():
        return candidate.resolve()

    if isinstance(arch, str):
        try:
            return builtin_arch_config_path(ArchName.from_value(arch))
        except ValueError:
            pass

    raise FileNotFoundError(f"architecture config not found for {arch!r}")
