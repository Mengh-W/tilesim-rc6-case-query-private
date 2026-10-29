# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""User-facing convenience APIs for TileSim."""

from __future__ import annotations

from typing import Any

from core.arch import (
    ArchName,
    BuiltinHardwareTarget,
    CustomHardwareTarget,
    HardwareTarget,
)
from core.backend.planning.core_mapping import CoreMappingFn
from core.common import BackendType
from core.common.artifact_export import export_operator_artifacts
from core.backend.planning.execution_plan import ExecutionPlan
from core.backend.evaluation.engine import evaluate
from core.backend.planning.default_planner import DefaultExecutionPlanner
from core.backend.evaluation.request import EvalInputs, EvaluationRequest, EvalOptions
from core.backend.planning.symbols import SymbolEnv
from core.common.backend_config import (
    BackendConfig,
    CostModelSelection,
    CostModelSuite,
    EvalConfig,
    resolve_backend,
)
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.verifier import VerifyOptions, verify_module
from core.backend.evaluation.cache_tracker import CacheMode
from core.backend.planning.policies import SchedulingPolicy
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput, OperatorResult, OutputOptions
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator

_OPERATOR_REGISTRY: dict[str, Any] = {}


def build_backend_config(
    *,
    target: HardwareTarget | None = None,
    layout_format: str | None = None,
    eval_config: EvalConfig | None = None,
    costmodel_selection: CostModelSelection | None = None,
) -> BackendConfig:
    """Build a backend config suitable for the new DSL evaluation path."""

    target = _public_hardware_target(target)
    if eval_config is None:
        eval_config = EvalConfig()
    return BackendConfig(
        target=target,
        layout_format=layout_format,
        costmodel=costmodel_selection or CostModelSelection(),
        eval_config=eval_config,
    )


def simulate_operator(
    operator,
    *,
    dynamic_shape: dict[str, Any] | None = None,
    backend_config: BackendConfig | None = None,
    target: HardwareTarget | None = None,
    scheduling_policy: SchedulingPolicy | None = None,
    core_mapping: CoreMappingFn | None = None,
    execution_plan: ExecutionPlan | None = None,
    costmodel_selection: CostModelSelection | None = None,
    cache_mode: CacheMode | str = CacheMode.OFF,
    output_options: OutputOptions | None = None,
    fast_mode: bool = False,
) -> OperatorResult:
    """Run a DSL prim_func through TS-MIR, SubTaskGraph, and EventEval."""

    cache_mode = CacheMode(cache_mode) if isinstance(cache_mode, str) else cache_mode
    if backend_config is not None and costmodel_selection is not None:
        raise TypeError("costmodel_selection must be set on BackendConfig when backend_config is provided")
    backend_config = backend_config or build_backend_config(
        target=target,
        costmodel_selection=costmodel_selection,
    )
    backend = resolve_backend(backend_config)
    module = dsl_to_mir(operator, dynamic_shape)
    verify_module(module, options=VerifyOptions(aiv_lanes_per_group=2))
    if not module.funcs:
        raise ValueError("DSL module has no function")
    symbols = SymbolEnv(dynamic_shape or {})
    concrete_plan = execution_plan or DefaultExecutionPlanner(
        cv_group_num=backend.cv_group_num,
        aiv_lanes_per_group=2,
        core_mapping=core_mapping,
        scheduling_policy=scheduling_policy,
        symbols=symbols,
    ).build_func(module.funcs[0])
    output_options = output_options or OutputOptions()
    request = EvaluationRequest(
        inputs=EvalInputs(symbols=symbols),
        backend=backend,
        execution=concrete_plan,
        options=EvalOptions(
            cache_mode=cache_mode,
            retain_trace=output_options.requires_trace(),
            collect_pipe_utilization=output_options.requires_pipe_utilization(),
            collect_debug_timeline=output_options.requires_debug_timeline(),
            fast_mode=fast_mode,
            critical_core_only=fast_mode,
        ),
    )
    result = evaluate(module, request)
    export_operator_artifacts(
        result,
        getattr(operator, "__name__", "TileSimOperator"),
        options=output_options,
        backend=backend,
    )
    return result


def register_operator(name: str | None = None):
    """Register an operator class or DSL function under a public name."""

    def decorator(operator):
        op_name = name or getattr(operator, "__name__", None)
        if not op_name:
            raise ValueError("operator name is required")
        _OPERATOR_REGISTRY[op_name] = operator
        return operator

    return decorator


def predict_operator(
    operator=None,
    op_input: OperatorInput | dict[str, Any] | None = None,
    *,
    op_name: str | None = None,
    **simulate_kwargs,
) -> OperatorResult:
    """Predict operator latency from an operator class, instance, or DSL func.

    ``EngineeringOperator`` classes/instances use their normal ``run`` method.
    Bare DSL functions use ``simulate_operator`` directly.
    Registered names can be invoked with ``predict_operator(op_name="...")``.
    """

    if isinstance(operator, dict) and op_input is None:
        op_input = operator
        operator = None
        op_name = op_name or op_input.get("op_name") or op_input.get("operator")
    if isinstance(operator, str):
        op_name = operator
        operator = None
    if operator is None:
        if op_name is None:
            raise ValueError("operator, op_name, or request dict is required")
        if op_name not in _OPERATOR_REGISTRY:
            raise ValueError(f"operator {op_name!r} is not registered")
        operator = _OPERATOR_REGISTRY[op_name]

    if isinstance(operator, EngineeringOperator):
        return operator.run()
    if isinstance(operator, type) and issubclass(operator, EngineeringOperator):
        if op_input is None:
            op_input = _op_input_from_kwargs(simulate_kwargs)
        if isinstance(op_input, dict):
            op_input = _normalize_public_request_dict(op_input)
            op_input = operator.op_input_convert(op_input)
        return operator(op_input).run()
    return simulate_operator(operator, **simulate_kwargs)


def explore_arch(*args, **kwargs):
    """Placeholder for the future microarchitecture exploration API."""

    raise NotImplementedError(
        "microarchitecture exploration is reserved for a later phase; "
        "use build_backend_config()/simulate_operator() for single-arch evaluation today"
    )


def _op_input_from_kwargs(kwargs: dict[str, Any]) -> OperatorInput:
    if "arch" in kwargs:
        raise TypeError("arch is no longer supported; pass target=BuiltinHardwareTarget(...) instead")
    for name in ("aic_core_num", "aiv_core_num"):
        if name in kwargs:
            raise TypeError(f"{name} must be set on HardwareTarget")
    target = _public_hardware_target(kwargs.get("target"))
    return OperatorInput(
        target=target,
        input_dict=kwargs.get("input_dict", {}),
        input_shapes=kwargs.get("input_shapes"),
        output_shapes=kwargs.get("output_shapes"),
        input_dtypes=kwargs.get("input_dtypes"),
        output_dtypes=kwargs.get("output_dtypes"),
        layout_format=kwargs.get("layout_format"),
        param=kwargs.get("param", OperatorExtraParam()),
    )


def _public_hardware_target(target: HardwareTarget | None) -> HardwareTarget:
    if target is None:
        return BuiltinHardwareTarget(ArchName.N910B1)
    if not isinstance(target, (BuiltinHardwareTarget, CustomHardwareTarget)):
        raise TypeError(
            "target must be a BuiltinHardwareTarget or CustomHardwareTarget"
        )
    return target


def _normalize_public_request_dict(request: dict[str, Any]) -> dict[str, Any]:
    if "accelerator" in request:
        raise TypeError(
            "accelerator is no longer supported; pass target=BuiltinHardwareTarget(...) instead"
        )
    for name in ("aic_core_num", "aiv_core_num"):
        if name in request:
            raise TypeError(f"{name} must be set on HardwareTarget")
    normalized = dict(request)
    normalized["target"] = _public_hardware_target(normalized.get("target"))
    return normalized


__all__ = [
    "BackendType",
    "CostModelSelection",
    "CostModelSuite",
    "build_backend_config",
    "explore_arch",
    "predict_operator",
    "register_operator",
    "simulate_operator",
]
