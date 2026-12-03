# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 symbols 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.common.static_expr import static_namespace


@dataclass(frozen=True)
class SymbolEnv:
    """处理 `SymbolEnv` 的职责。"""

    values: dict[str, Any] = field(default_factory=dict)

    def resolve(self, value: Any) -> Any:
        """解析当前对象相关内容。"""
        if isinstance(value, str):
            if value in self.values:
                return self.resolve(self.values[value])
            try:
                return eval(value, {"__builtins__": {}}, self._namespace())
            except Exception:
                return value
        if isinstance(value, tuple):
            return tuple(self.resolve(item) for item in value)
        if isinstance(value, list):
            return [self.resolve(item) for item in value]
        if isinstance(value, dict):
            return {key: self.resolve(item) for key, item in value.items()}
        return value

    def require_int(self, value: Any, *, context: str = "") -> int:
        """处理 `require_int` 的职责。"""
        resolved = self.resolve(value)
        if isinstance(resolved, bool) or not isinstance(resolved, int):
            prefix = f"{context}: " if context else ""
            raise ValueError(f"{prefix}expected integer symbolic value, got {value!r} -> {resolved!r}")
        return resolved

    def merged(self, extra: dict[str, Any] | None = None) -> "SymbolEnv":
        """处理 `merged` 的职责。"""
        if not extra:
            return self
        return SymbolEnv({**self.values, **extra})

    def _namespace(self) -> dict[str, Any]:
        """处理 `_namespace` 的职责。"""
        resolved_values: dict[str, Any] = {}
        for key, value in self.values.items():
            if isinstance(value, str) and value != key:
                try:
                    resolved_values[key] = eval(value, {"__builtins__": {}}, {**resolved_values, **self.values})
                except Exception:
                    resolved_values[key] = value
            else:
                resolved_values[key] = value
        return static_namespace(resolved_values)
