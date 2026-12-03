"""Registry for extensible hardware performance functions."""

from collections.abc import Callable
from typing import Any


PerformanceFunction = Callable[[dict[str, Any], dict[str, Any]], float]


class PerformanceFunctionRegistry:
    def __init__(self) -> None:
        self._functions: dict[str, PerformanceFunction] = {}

    def register(self, name: str):
        def decorator(function: PerformanceFunction) -> PerformanceFunction:
            if name in self._functions:
                raise ValueError(f"Performance function '{name}' is already registered")
            self._functions[name] = function
            return function
        return decorator

    def evaluate(self, name: str, request: dict[str, Any], params: dict[str, Any]) -> float:
        try:
            function = self._functions[name]
        except KeyError as exc:
            raise KeyError(f"Unknown performance function '{name}'") from exc
        return function(request, params)


PERFORMANCE_FUNCTIONS = PerformanceFunctionRegistry()
