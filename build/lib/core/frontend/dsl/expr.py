# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""
from __future__ import annotations

import ast
import re
from typing import Any

from core.common.static_expr import eval_static_expr
from core.frontend.ir.mir.core import Value


def expr_to_source(expr: ast.AST) -> str:
    """处理 `expr_to_source` 的职责。"""
    return ast.unparse(expr)


class ExprEvaluator:
    """处理 `ExprEvaluator` 的职责。"""

    def __init__(self, dynamic_shape: dict[str, int] | None = None, env: dict[str, Value] | None = None):
        """初始化实例。"""
        self.dynamic_shape = dynamic_shape or {}
        self.env = env if env is not None else {}

    def const_or_expr(self, value: ast.AST | Any, *, fold_constants: bool = False) -> Any:
        """处理 `const_or_expr` 的职责。"""
        if value is None:
            return None
        if not isinstance(value, ast.AST):
            return value
        try:
            return ast.literal_eval(value)
        except Exception:
            expr = expr_to_source(value)
            if expr in self.dynamic_shape:
                return self.dynamic_shape[expr]

            evaluated = self.eval_static_expr(expr, fold_constants=fold_constants)
            if evaluated is not None:
                return evaluated

            substituted = self.substitute_dynamic_symbols(self.substitute_local_symbols(expr))
            evaluated = self.eval_static_expr(substituted, fold_constants=fold_constants)
            if evaluated is not None:
                return evaluated
            return substituted

    def eval_static_expr(self, expr: str, *, fold_constants: bool = False) -> Any | None:
        """处理 `eval_static_expr` 的职责。"""
        if not self.dynamic_shape and not fold_constants:
            return None
        try:
            return eval_static_expr(expr, self.dynamic_shape)
        except Exception:
            return None

    def substitute_local_symbols(self, expr: str) -> str:
        """处理 `substitute_local_symbols` 的职责。"""
        result = expr
        for _ in range(8):
            changed = False
            for name, value in self.env.items():
                if name == expr:
                    replacement = value.attrs.get("const", value.attrs.get("expr"))
                else:
                    replacement = value.attrs.get("expr")
                if replacement is None:
                    continue
                new_result = re.sub(rf"\b{re.escape(name)}\b", f"({replacement})", result)
                if new_result != result:
                    result = new_result
                    changed = True
            if not changed:
                break
        return result

    def substitute_dynamic_symbols(self, expr: str) -> str:
        """处理 `substitute_dynamic_symbols` 的职责。"""
        result = expr
        for name, value in self.dynamic_shape.items():
            if isinstance(value, (int, float, bool)):
                result = re.sub(rf"\b{re.escape(name)}\b", repr(value), result)
        return result
