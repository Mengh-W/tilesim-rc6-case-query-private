"""提供当前模块的相关实现。"""

from types import SimpleNamespace
from typing import Any


def static_namespace(env: dict[str, Any] | None = None) -> dict[str, Any]:
    """处理 `static_namespace` 的职责。"""
    t_namespace = SimpleNamespace(ceildiv=lambda a, b: (a + b - 1) // b, min=min, max=max)
    return {**(env or {}), "T": t_namespace, "ceildiv": lambda a, b: (a + b - 1) // b, "min": min, "max": max}


def eval_static_expr(expr: str, env: dict[str, Any] | None = None, **extra: Any) -> Any:
    """处理 `eval_static_expr` 的职责。"""
    namespace = {**static_namespace(env), **extra}
    return eval(expr, {"__builtins__": {}}, namespace)
