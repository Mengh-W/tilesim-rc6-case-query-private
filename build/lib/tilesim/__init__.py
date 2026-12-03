# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Public TileSim API.

The ``tilesim`` package is intentionally thin: it exposes stable user-facing
entry points while the implementation can continue to evolve under ``core``.
"""

from core.arch import (
    ArchFamily,
    ArchName,
    BuiltinHardwareTarget,
    CustomHardwareTarget,
    builtin_arch_names,
    load_arch_config,
)
from core.backend.planning import (
    CoreBinding,
    LinearIndexMapping,
    MappingContext,
    RoundRobinMapping,
    Swizzle2DMapping,
    by_index,
)
from core.backend.evaluation import CostModelSelection, CostModelSuite
from core.common.backend_config import BackendConfig, EvalConfig, L2CachePolicy
from core.frontend.dsl import T
from core.backend.planning.policies import (
    LexicographicPolicy,
)
from core.pipeline.basic_operator import BasicOperator, OperatorExtraParam, OperatorInput, OperatorResult, OutputOptions
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.backend.tile_op_costmodel import (
    TileEntity,
    TileOpCode,
    TileOpContext,
    TileOpDispatchMetadata,
    TileOpDispatchResult,
    TileOpEntity,
    TileOpLatency,
    TileOpModelSelection,
    TileOpModelStatus,
    TileOpModelType,
    TileOpRequest,
    TileOpType,
    predict_tileop,
    predict_tileop_with_selection,
    tileop_model,
)
from tilesim.api import build_backend_config, explore_arch, predict_operator, predict_ttir, register_operator, simulate_operator


from tilesim.bottleneck_analysis import BottleneckContext, analyze_bottlenecks, bottleneck_analyzers

__all__ = [
    "BottleneckContext", "analyze_bottlenecks", "bottleneck_analyzers",
    "ArchName",
    "ArchFamily",
    "BasicOperator",
    "BackendConfig",
    "BuiltinHardwareTarget",
    "CoreBinding",
    "CostModelSelection",
    "CostModelSuite",
    "CustomHardwareTarget",
    "EngineeringOperator",
    "EvalConfig",
    "L2CachePolicy",
    "LinearIndexMapping",
    "LexicographicPolicy",
    "MappingContext",
    "OperatorExtraParam",
    "OperatorInput",
    "OperatorResult",
    "OutputOptions",
    "RoundRobinMapping",
    "Swizzle2DMapping",
    "T",
    "TheoreticalOperator",
    "TileEntity",
    "TileOpCode",
    "TileOpContext",
    "TileOpDispatchMetadata",
    "TileOpDispatchResult",
    "TileOpEntity",
    "TileOpLatency",
    "TileOpModelSelection",
    "TileOpModelStatus",
    "TileOpModelType",
    "TileOpRequest",
    "TileOpType",
    "build_backend_config",
    "builtin_arch_names",
    "by_index",
    "explore_arch",
    "load_arch_config",
    "predict_operator",
    "predict_tileop",
    "predict_tileop_with_selection",
    "predict_ttir",
    "register_operator",
    "simulate_operator",
    "tileop_model",
]
