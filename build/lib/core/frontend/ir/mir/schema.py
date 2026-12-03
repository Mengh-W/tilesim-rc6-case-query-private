# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 schema 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.common.entity import CoreUnit
from core.common.tile_op_enum import TileOpCode
from core.frontend.ir.mir.effects import EffectKind


@dataclass(frozen=True)
class AttrDef:
    """处理 `AttrDef` 的职责。"""
    type: str
    default: Any = None
    required: bool = False

    def validate(self, name: str, value: Any, op_name: str):
        """校验当前对象相关内容。"""
        if value is None:
            if self.required:
                raise ValueError(f"Attr '{name}' for op '{op_name}' cannot be None")
            return

        if self.type == "bool":
            if not isinstance(value, bool):
                raise TypeError(f"Attr '{name}' for op '{op_name}' must be bool")
            return

        if self.type == "int":
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"Attr '{name}' for op '{op_name}' must be int")
            return

        if self.type == "str":
            if not isinstance(value, str):
                raise TypeError(f"Attr '{name}' for op '{op_name}' must be str")
            return

        if self.type == "expr":
            return

        if self.type == "list":
            if not isinstance(value, list):
                raise TypeError(f"Attr '{name}' for op '{op_name}' must be list")
            return

        raise ValueError(f"Unsupported attr type '{self.type}' for op '{op_name}'")


@dataclass(frozen=True)
class EffectDef:
    """处理 `EffectDef` 的职责。"""
    operand: str
    kind: EffectKind


@dataclass(frozen=True)
class OpDef:
    """处理 `OpDef` 的职责。"""
    name: str
    op_code: TileOpCode
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    attrs: dict[str, AttrDef] = field(default_factory=dict)
    effects: tuple[EffectDef, ...] = ()
    core_units: tuple[CoreUnit, ...] = ()
    costmodel_key: str | None = None
    input_count_options: tuple[int, ...] = ()
    variadic_inputs: bool = False
    variadic_outputs: bool = False

    def normalize_attrs(self, attrs: dict[str, Any] | None = None) -> dict[str, Any]:
        """规范化attrs相关内容。"""
        normalized = dict(attrs or {})
        for name, attr_def in self.attrs.items():
            if name not in normalized:
                if attr_def.required:
                    raise ValueError(f"Missing required attr '{name}' for op '{self.name}'")
                normalized[name] = attr_def.default
        unknown = set(normalized) - set(self.attrs)
        if unknown:
            raise ValueError(f"Unknown attrs for op '{self.name}': {sorted(unknown)}")
        for name, value in normalized.items():
            self.attrs[name].validate(name, value, self.name)
        return normalized
