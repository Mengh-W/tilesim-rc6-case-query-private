# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供工程执行计划的事件级评估入口。"""
from __future__ import annotations
from dataclasses import replace

from core.backend.evaluation.request import EvaluationRequest
from core.backend.evaluation.shared_hbm import FullCoreHBMEvaluator
from core.backend.evaluation.budget import ExecutionBudget
from core.frontend.ir.mir.core import FuncOp, Module
from core.backend.evaluation.cache_tracker import CacheMode, cache_capacities_from_arc
from core.backend.evaluation.duration_provider import MirCostModelDurationProvider
from core.backend.evaluation.evaluator import EventEvaluator
from core.pipeline.basic_operator import OperatorResult


def evaluate(program: Module | FuncOp, request: EvaluationRequest) -> OperatorResult:
    from dataclasses import asdict
    result = _evaluate(program, request)
    config = request.backend.eval_config
    result.tuning_result["engineering_policy"] = {
        "copy_overlap": config.copy_overlap,
        "strict_costmodel_status": config.strict_costmodel_status,
        "l2_cache": asdict(config.l2_cache),
    }
    return result


def _evaluate(program: Module | FuncOp, request: EvaluationRequest) -> OperatorResult:
    """按具体执行计划评估 MIR，并返回公开结果。"""

    func = _as_func(program)
    _require_concrete_execution(request)
    shared_hbm = request.backend.hardware.config.performance.shared_hbm
    if shared_hbm is not None and not request.backend.eval_config.copy_overlap:
        raise ValueError(
            "shared_hbm requires copy_overlap=True; remove shared_hbm for the baseline scheduler"
        )
    if request.backend.eval_config.strict_costmodel_status and request.backend.eval_config.copy_overlap:
        raise RuntimeError("strict_costmodel_status=True rejects experimental_copy_overlap; set copy_overlap=False")
    if request.backend.eval_config.l2_cache.model == "sdcm":
        from core.backend.evaluation.l2_access import UnsupportedL2Access, SDCMCostModelError
        try:
            return _evaluate_sdcm(func, request)
        except UnsupportedL2Access as exc:
            policy = request.backend.eval_config.l2_cache
            if isinstance(exc, SDCMCostModelError) or policy.on_unsupported == "error" or request.backend.eval_config.strict_costmodel_status:
                raise
            # Re-evaluate from a fresh evaluator: never mix partial SDCM state
            # with an unmodeled remainder, and never invent a hit probability.
            config = replace(request.backend.eval_config,
                             l2_cache=replace(policy, model="off", shared_mode="representative"))
            result = _evaluate(func, replace(request, backend=replace(request.backend, eval_config=config)))
            result.tuning_result['l2_cache'] = {
                'requested_model': 'sdcm', 'effective_model': 'off',
                'status': 'unsupported', 'reason': str(exc),
            }
            return result
    if request.backend.eval_config.copy_overlap:
        from core.backend.evaluation.copy_overlap import CopyOverlapEvaluator, PreparedCopyDurationProvider
        evaluator_type = CopyOverlapEvaluator
        if shared_hbm is not None:
            evaluator_type = FullCoreHBMEvaluator
        options = replace(
            request.options,
            fast_mode=False,
            critical_core_only=False,
            subtask_profile_cache=False,
        )
        result = _evaluate_once(
            func,
            replace(request, options=options),
            PreparedCopyDurationProvider(request.backend),
            evaluator_type,
        ).operator_result
        result.tuning_result["copy_overlap"] = _copy_overlap_metadata(shared_hbm)
        return result
    return _evaluate_once(func, request, MirCostModelDurationProvider(request.backend)).operator_result


def _evaluate_once(func, request, provider, evaluator_type=EventEvaluator):
    backend = request.backend
    cache_mode = request.options.cache_mode
    cache_capacities: dict = {}
    if cache_mode != CacheMode.OFF:
        cache_capacities = cache_capacities_from_arc(backend.hardware.config)
    evaluator = evaluator_type(
        cv_group_num=backend.cv_group_num,
        aiv_lanes_per_group=backend.aiv_lanes_per_group,
        duration_provider=provider,
        execution_plan=request.execution,
        symbols=request.inputs.symbols,
        cache_mode=cache_mode,
        cache_capacities=cache_capacities,
        retain_trace=request.options.retain_trace,
        collect_pipe_utilization=request.options.collect_pipe_utilization,
        collect_debug_timeline=request.options.collect_debug_timeline,
        fast_mode=request.options.fast_mode,
        critical_core_only=request.options.critical_core_only,
        subtask_profile_cache=request.options.subtask_profile_cache,
        collect_small_packets=request.options.collect_small_packets,
    )
    budget = None
    if request.options.max_execution_steps is not None or request.options.max_execution_seconds is not None:
        budget = ExecutionBudget(request.options.max_execution_steps, request.options.max_execution_seconds)
        evaluator._execution_checkpoint = budget.step
    result = evaluator.run_func(func)
    if isinstance(evaluator, FullCoreHBMEvaluator):
        result.operator_result.tuning_result["shared_hbm"] = evaluator.hbm_summary
    if budget is not None:
        budget.check_time()
    result.operator_result._runtime_profile.update(getattr(evaluator, "online_profile", {}))
    return result


def _evaluate_sdcm(func, request):
    from core.backend.evaluation.l2_evaluation import OnlineSDCMDurationProvider
    from core.backend.evaluation.l2_scheduler import SDCMEventEvaluator

    arc = request.backend.hardware.config
    shared_hbm = arc.performance.shared_hbm
    config = arc.l2_model_sdcm
    if config is None:
        from core.backend.evaluation.l2_access import UnsupportedL2Access
        raise UnsupportedL2Access("SDCM enabled but hardware has no l2_model_sdcm parameters")
    if request.backend.eval_config.l2_hit_pipeline_roles or arc.performance.l2_hit_rate is not None:
        raise ValueError("SDCM conflicts with manual role/global L2 hit configuration")
    exact_options = replace(
        request.options,
        fast_mode=False,
        critical_core_only=False,
        subtask_profile_cache=False,
    )
    evaluator_type = SDCMEventEvaluator
    if request.backend.eval_config.copy_overlap:
        from core.backend.evaluation.copy_overlap import CopyOverlapEvaluator
        evaluator_type = CopyOverlapEvaluator
    if request.backend.eval_config.l2_cache.shared_mode != "representative":
        if shared_hbm is not None:
            raise ValueError("shared_hbm requires representative L2 mode")
        from core.backend.evaluation.l2_shared import SharedL2DurationProvider
        provider = SharedL2DurationProvider(request.backend)
    else:
        provider = OnlineSDCMDurationProvider(request.backend)
        if shared_hbm is not None:
            evaluator_type = FullCoreHBMEvaluator
    result = _evaluate_once(func, replace(request, options=exact_options), provider,
                            evaluator_type).operator_result
    for old, new in (("l2_prepare_history_s", "graph_prepare_history_s"),
                     ("l2_online_schedule_s", "graph_schedule_s"),
                     ("l2_event_count", "graph_event_count"),
                     ("l2_dependency_count", "graph_dependency_count")):
        result._runtime_profile[old] = result._runtime_profile.get(new, 0)
    statistics = provider.history.result.statistics
    result.l2_statistics = statistics
    result.l2_access_rate = statistics.hit_rate
    result.tuning_result["l2_cache"] = {
        "model": "sdcm_gcd_v1",
        "order_model": "online_start_v1",
        "passes": 1,
        "state": "cold",
        "write_allocate": True,
        "fill_model": "atomic_at_start",
        "status": "modeled" if provider.transfers else "no_accesses",
        "effective_capacity_bytes": config.effective_capacity_bytes(),
        "associativity": config.associativity,
        "unit_bytes": provider.history.result.unit_bytes,
        "transfer_count": len(provider.history.groups),
        "canonical_access_count": provider.canonical_access_count,
        "full_core_evaluation": True,
        "subtask_profile_replay": False,
        "requested_fast_mode": request.options.fast_mode,
        "requested_critical_core_only": request.options.critical_core_only,
        **statistics.to_dict(),
    }
    if hasattr(provider, "shared_metadata"):
        result.tuning_result["l2_cache"].update(provider.shared_metadata)
    if request.backend.eval_config.copy_overlap:
        result.tuning_result["copy_overlap"] = _copy_overlap_metadata(shared_hbm)
    result._diagnostics["l2_cache"] = {"runs": [dict(result.tuning_result["l2_cache"])]}
    return result


def _copy_overlap_metadata(shared_hbm=None):
    return {
        "experimental": True,
        "issue_interval_us": 0.0,
        "scope": "COPY and physical transfer APIs; all configured paths and L2 modes",
        "bandwidth_service": "clamped curve secant between half and full burst length; uncalibrated",
        "hit_handling": "split current HIT/MISS blended completion curve",
        "queue_capacity": "unbounded",
        "shared_contention": (
            shared_hbm.scope
            + ": aggregate and independent per-group read/AIC-write/AIV-write HBM caps; proportional native demand"
            if shared_hbm is not None
            else "static configured core-count curve"
        ),
        "component_time": "service intervals; trace start/end is request lifetime",
        "full_core_evaluation": True,
        "subtask_profile_replay": False,
    }


def _as_func(program: Module | FuncOp) -> FuncOp:
    """从模块或函数输入中取得唯一待评估函数。"""
    if isinstance(program, FuncOp):
        return program
    if isinstance(program, Module):
        if not program.funcs:
            raise ValueError("TS-MIR module has no function")
        return program.funcs[0]
    raise TypeError(f"unsupported evaluatable program type: {type(program).__name__}")


def _require_concrete_execution(request: EvaluationRequest):
    """确认评估请求已携带具体 placement 和 ordering。"""
    if not request.execution.placement.bindings:
        raise ValueError("EvaluationRequest.execution.placement.bindings must be concrete before evaluate()")
    if not request.execution.ordering.subtask_order:
        raise ValueError("EvaluationRequest.execution.ordering.subtask_order must be concrete before evaluate()")
