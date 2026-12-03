# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供 dsl_to_mir_eng_sim 相关实现。"""
from __future__ import annotations

import time

from core.common.backend_config import ResolvedBackend
from core.backend.planning.execution_plan import ExecutionPlan
from core.backend.planning.symbols import SymbolEnv
from core.backend.planning.core_mapping import CoreMappingFn
from core.backend.planning.policies import SchedulingPolicy
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.pipeline.basic_operator import OperatorResult
from core.pipeline.mir_to_eng import mir_module_to_eng_sim


def dsl_to_mir_eng_sim(
    operator,
    backend: ResolvedBackend,
    dynamic_shape: dict[str, int] = None,
    core_mapping: CoreMappingFn | None = None,
    execution_plan: ExecutionPlan | None = None,
    retain_trace: bool = True,
    collect_pipe_utilization: bool = True,
    collect_debug_timeline: bool = True,
    fast_mode: bool = False,
    *,
    scheduling_policy: SchedulingPolicy | None = None,
    retain_analysis_inputs: bool = False,
    collect_small_packets: bool = False,
) -> OperatorResult:
    """处理 `dsl_to_mir_eng_sim` 的职责。"""
    phase_start = time.perf_counter()
    module = dsl_to_mir(operator, dynamic_shape)
    dsl_lowering_s = time.perf_counter() - phase_start
    result = mir_module_to_eng_sim(
        module,
        backend,
        core_mapping=core_mapping,
        scheduling_policy=scheduling_policy,
        execution_plan=execution_plan,
        symbols=SymbolEnv(dynamic_shape or {}),
        retain_trace=retain_trace,
        retain_analysis_inputs=retain_analysis_inputs,
        collect_small_packets=collect_small_packets,
        collect_pipe_utilization=collect_pipe_utilization,
        collect_debug_timeline=collect_debug_timeline,
        fast_mode=fast_mode,
    )
    result._runtime_profile["dsl_to_mir_s"] = dsl_lowering_s
    return result
