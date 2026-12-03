# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 mir_to_eng 相关实现。"""
from __future__ import annotations

import time

from core.backend.evaluation.engine import evaluate
from core.backend.evaluation.request import EvalInputs, EvalOptions, EvaluationRequest
from core.backend.planning.core_mapping import CoreMappingFn
from core.backend.planning.policies import SchedulingPolicy
from core.backend.planning.default_planner import DefaultExecutionPlanner
from core.backend.planning.execution_plan import ExecutionPlan
from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import ResolvedBackend
from core.common.entity import BackendType
from core.frontend.ir.mir.core import Module
from core.frontend.ir.mir.verifier import VerifyOptions, verify_module
from core.performance_analysis.small_packets import annotate_source
from core.pipeline.basic_operator import MirAnalysisInput, OperatorResult
from core.pipeline.kernel_launch import record_kernel_launch_overhead


def mir_module_to_eng_sim(
    module: Module,
    backend: ResolvedBackend,
    core_mapping: CoreMappingFn | None = None,
    execution_plan: ExecutionPlan | None = None,
    symbols: SymbolEnv | None = None,
    retain_trace: bool = True,
    collect_pipe_utilization: bool = True,
    collect_debug_timeline: bool = True,
    fast_mode: bool = False,
    *,
    scheduling_policy: SchedulingPolicy | None = None,
    retain_analysis_inputs: bool = False,
    collect_small_packets: bool = False,
) -> OperatorResult:
    """处理 `mir_module_to_eng_sim` 的职责。"""
    if not module.funcs:
        raise ValueError("TS-MIR module has no function")
    profile: dict[str, float] = {}
    phase_start = time.perf_counter()
    verify_module(module, options=VerifyOptions(aiv_lanes_per_group=backend.aiv_lanes_per_group))
    profile["mir_verify_s"] = time.perf_counter() - phase_start
    symbols = symbols or SymbolEnv({})
    phase_start = time.perf_counter()
    concrete_plan = execution_plan or DefaultExecutionPlanner(
        cv_group_num=backend.cv_group_num,
        aiv_lanes_per_group=backend.aiv_lanes_per_group,
        core_mapping=core_mapping,
        scheduling_policy=scheduling_policy,
        symbols=symbols,
    ).build_func(module.funcs[0])
    profile["execution_plan_s"] = time.perf_counter() - phase_start
    request = EvaluationRequest(
        inputs=EvalInputs(symbols=symbols),
        backend=backend,
        execution=concrete_plan,
        options=EvalOptions(
            retain_trace=retain_trace,
            collect_small_packets=collect_small_packets,
            collect_pipe_utilization=collect_pipe_utilization,
            collect_debug_timeline=collect_debug_timeline,
            fast_mode=fast_mode,
            critical_core_only=fast_mode,
        ),
    )
    phase_start = time.perf_counter()
    result = evaluate(module, request)
    profile["event_evaluate_s"] = time.perf_counter() - phase_start
    result._runtime_profile.update(profile)
    source = module.attrs.get("source_ir")
    if collect_small_packets and source:
        annotate_source(result, source["text"], source["file"], source["kind"],
                        source.get("output_dir"))
    if retain_analysis_inputs:
        result.mir_inputs.append(MirAnalysisInput(module, backend, symbols, request))
    return record_kernel_launch_overhead(result, backend, BackendType.ENG)
