# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 request 相关实现。"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import BackendConfig, ResolvedBackend, resolve_backend
from core.backend.planning.execution_plan import ExecutionPlan
from core.backend.planning.symbols import SymbolEnv
from core.backend.evaluation.cache_tracker import CacheMode


@dataclass(frozen=True)
class EvalInputs:
    """处理 `EvalInputs` 的职责。"""
    symbols: SymbolEnv = field(default_factory=SymbolEnv)


@dataclass(frozen=True)
class EvalOptions:
    """处理 `EvalOptions` 的职责。"""
    verify: bool = True
    trace: bool = False
    summary: bool = True
    cache_mode: CacheMode = CacheMode.OFF
    # F4: when False, EventEvaluator skips building result.trace (the per-event dict list),
    # collapsing the gen2 working set for large-N latency-only runs. Default True keeps
    # the trace (chrome-trace export / offline analysis rely on it).
    retain_trace: bool = True
    collect_pipe_utilization: bool = True
    collect_debug_timeline: bool = True
    fast_mode: bool = False
    critical_core_only: bool = False
    subtask_profile_cache: bool = True
    collect_small_packets: bool = False
    # Optional cooperative limits. Ordinary prediction leaves both disabled.
    max_execution_steps: int | None = None
    max_execution_seconds: float | None = None
    def __post_init__(self):
        # Normalize str -> CacheMode so every consumer (engine, EventEvaluator,
        # CacheTracker.summary) can rely on a real enum member and ``.value``.
        """初始化派生状态。"""
        if self.max_execution_steps is not None and (type(self.max_execution_steps) is not int or self.max_execution_steps < 1):
            raise ValueError('max_execution_steps must be a positive integer')
        if self.max_execution_seconds is not None and (type(self.max_execution_seconds) not in (int, float)
                or not math.isfinite(self.max_execution_seconds) or self.max_execution_seconds <= 0):
            raise ValueError('max_execution_seconds must be finite and positive')
        if not isinstance(self.cache_mode, CacheMode):
            object.__setattr__(self, "cache_mode", CacheMode(self.cache_mode))


@dataclass(frozen=True)
class EvaluationRequest:
    """处理 `EvaluationRequest` 的职责。"""
    inputs: EvalInputs = field(default_factory=EvalInputs)
    backend: ResolvedBackend = field(
        default_factory=lambda: resolve_backend(
            BackendConfig(target=BuiltinHardwareTarget(ArchName.N910B1))
        )
    )
    execution: ExecutionPlan = field(default_factory=ExecutionPlan)
    options: EvalOptions = field(default_factory=EvalOptions)

    def __post_init__(self):
        """初始化派生状态。"""
        if not isinstance(self.backend, ResolvedBackend):
            raise TypeError(
                "EvaluationRequest.backend must be a ResolvedBackend; "
                "resolve BackendConfig at the pipeline boundary"
            )
