"""Architecture configuration loader."""

from __future__ import annotations

from copy import deepcopy
import csv
from functools import lru_cache
from pathlib import Path
from typing import Any, TYPE_CHECKING

import yaml

from core.arch.config import ArcConfig
from core.arch.names import ArchName
from core.arch.config_paths import resolve_arch_config_path

if TYPE_CHECKING:
    from core.arch.target import HardwareTarget

_LEGACY_GIB_TO_DECIMAL_GB = 1024 ** 3 / 1_000_000_000


def _resolve_file(value: str | None, base: Path) -> str | None:
    if value is None:
        return None
    path = Path(value)
    return str(path if path.is_absolute() else (base / path).resolve())


def _load_bandwidth_table(path: Path, config: dict[str, Any]) -> None:
    paths = config.setdefault("paths", {})
    with path.open(encoding="utf-8") as file:
        for row in csv.DictReader(file):
            name = f"{row['src_mem']}->{row['dst_mem']}"
            item = paths.setdefault(name, {"model": "table_per_core_bandwidth_v1"})
            gbps = float(row["bandwidth(GB/s)"]) * _LEGACY_GIB_TO_DECIMAL_GB
            core_count = int(row["core_num"])
            if core_count < 0:
                item["default_gbps_per_core"] = gbps
            else:
                item.setdefault("per_core_gbps", {})[str(core_count)] = gbps


@lru_cache(maxsize=64)
def _load_yaml_cached(path_key: str) -> dict[str, Any]:
    path = Path(path_key)
    with path.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data or {}


def _load_yaml(path: Path) -> dict[str, Any]:
    # Return a copy because config assembly mutates nested mappings (e.g. resolving
    # performance tables) and ArcConfig instances may be adjusted at runtime.
    return deepcopy(_load_yaml_cached(str(path.resolve())))


def _load_performance_models(value: str | dict[str, Any], base: Path) -> dict[str, Any]:
    if isinstance(value, str):
        performance_path = Path(_resolve_file(value, base))
        performance = _load_yaml(performance_path)
        performance_base = performance_path.parent
    elif isinstance(value, dict):
        performance = {}
        performance_base = base
        for key, item in value.items():
            if isinstance(item, str):
                model_path = Path(_resolve_file(item, base))
                model_data = _load_yaml(model_path)
                performance[key] = model_data.get(key, model_data)
            elif isinstance(item, dict):
                performance[key] = item
            else:
                raise TypeError(f"performance_models.{key} must be a path or mapping")
    else:
        raise TypeError("performance_models must be a path or mapping")

    table = performance.get("bandwidth", {}).pop("table", None)
    if table:
        _load_bandwidth_table((performance_base / table).resolve(), performance["bandwidth"])
    return performance


def load_arch_config(arch: ArchName | str | Path | HardwareTarget) -> ArcConfig:
    # Import lazily because target resolution itself uses this loader.
    from core.arch.target import BuiltinHardwareTarget, CustomHardwareTarget

    if isinstance(arch, BuiltinHardwareTarget):
        arch = arch.arch
    elif isinstance(arch, CustomHardwareTarget):
        arch = arch.config_path
    config_path = resolve_arch_config_path(arch)
    base = config_path.parent
    data = _load_yaml(config_path)

    if "arch_family" not in data:
        raise ValueError(f"architecture config {config_path} is missing required field 'arch_family'")

    data["vec_intrinsics"] = _resolve_file(data.get("vec_intrinsics"), base)
    data["vec_no_bank_conflict_intrinsics"] = _resolve_file(
        data.get("vec_no_bank_conflict_intrinsics"), base
    )
    data["vec_dependencies"] = _resolve_file(data.get("vec_dependencies"), base)
    data["vec_states"] = _resolve_file(data.get("vec_states"), base)
    data["cce_intrinsics"] = _resolve_file(data.get("cce_intrinsics"), base)
    data["performance_models"] = _load_performance_models(data.pop("performance_models"), base)
    return ArcConfig(**data)


load_arc_config = load_arch_config

__all__ = ["load_arc_config", "load_arch_config"]
