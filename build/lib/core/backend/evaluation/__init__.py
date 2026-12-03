# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.common.backend_config import CostModelSelection, CostModelSuite, ResolvedBackend
from core.backend.evaluation.cache_tracker import CacheCapacityDeadlock, CacheId, CacheMode
from core.backend.evaluation.dependence import SubTaskAccessSummary, build_subtask_dependencies, verify_subtask_dag
from core.backend.evaluation.duration_provider import (
    DefaultDurationProvider,
    DurationProvider,
    DurationResult,
    MirCostModelDurationProvider,
)
from core.backend.evaluation.evaluator import EventEvaluator, EventEvalResult
from core.backend.evaluation.request import EvalInputs, EvalOptions, EvaluationRequest

__all__ = [
    "CacheCapacityDeadlock",
    "CacheId",
    "CacheMode",
    "CostModelSelection",
    "CostModelSuite",
    "ResolvedBackend",
    "DefaultDurationProvider",
    "DurationProvider",
    "DurationResult",
    "EvalInputs",
    "EvalOptions",
    "EvaluationRequest",
    "EventEvalResult",
    "EventEvaluator",
    "MirCostModelDurationProvider",
    "SubTaskAccessSummary",
    "build_subtask_dependencies",
    "evaluate",
    "verify_subtask_dag",
]


def __getattr__(name: str):
    """实现对应的 Python 协议。"""
    if name == "evaluate":
        from core.backend.evaluation.engine import evaluate

        return evaluate
    raise AttributeError(name)
