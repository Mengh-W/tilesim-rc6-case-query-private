# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Public operator modeling API."""

from core.backend.planning import (
    CoreBinding,
    LinearIndexMapping,
    MappingContext,
    RoundRobinMapping,
    Swizzle2DMapping,
    by_index,
)
from core.pipeline.basic_operator import BasicOperator, OperatorExtraParam, OperatorInput, OperatorResult, OutputOptions
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from tilesim.api import predict_operator, register_operator, simulate_operator

__all__ = [
    "BasicOperator",
    "CoreBinding",
    "EngineeringOperator",
    "LinearIndexMapping",
    "MappingContext",
    "OperatorExtraParam",
    "OperatorInput",
    "OperatorResult",
    "OutputOptions",
    "RoundRobinMapping",
    "Swizzle2DMapping",
    "TheoreticalOperator",
    "by_index",
    "predict_operator",
    "register_operator",
    "simulate_operator",
]
