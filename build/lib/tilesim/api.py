# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""User-facing convenience APIs for TileSim."""

from __future__ import annotations

import math
from copy import copy
from dataclasses import replace
from typing import Any
from pathlib import Path

from core.performance_analysis.report import export_bottleneck_report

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
from core.backend.evaluation.l2_access import SDCMCostModelError
from core.backend.planning.default_planner import DefaultExecutionPlanner
from core.backend.evaluation.request import EvalInputs, EvaluationRequest, EvalOptions
from core.backend.planning.symbols import SymbolEnv
from core.backend.tile_op_costmodel.triton.handlers import MissingTritonCalibration, UnsupportedTritonTileOp
from core.backend.tile_op_costmodel.triton.calibration import NoUsableCalibration, load_data
from core.common.backend_config import (
    BackendConfig,
    CostModelSelection,
    CostModelSuite,
    EvalConfig,
    resolve_backend,
)
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.adaptor.ttir.semantics import UnsupportedTTIR
from core.frontend.adaptor.ttir.ttir_utils import TTIRExtraParam
from core.frontend.ir.mir.verifier import VerifyOptions, verify_module
from core.backend.evaluation.cache_tracker import CacheMode
from core.backend.planning.policies import SchedulingPolicy
from core.pipeline.basic_operator import BasicOperator, MirAnalysisInput, OperatorExtraParam, OperatorInput, OperatorResult, OutputOptions
from core.pipeline.kernel_launch import finalize_kernel_launch_overhead
from core.pipeline.triton.ttir_to_eng_sim import ttir_to_eng_sim
from tilesim.bottleneck_analysis import BottleneckContext, analyze_bottlenecks, normalize_bottleneck_request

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
    bottleneck_analysis: dict | None = None,
    source_path: str | None = None,
    bottleneck_output_dir: str | Path | None = None,
) -> OperatorResult:
    """Run a DSL prim_func through TS-MIR, SubTaskGraph, and EventEval."""

    analysis_request = (normalize_bottleneck_request(bottleneck_analysis)
                        if bottleneck_analysis is not None else None)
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
            collect_small_packets=output_options.collect_small_packets,
            collect_pipe_utilization=output_options.requires_pipe_utilization(),
            collect_debug_timeline=output_options.requires_debug_timeline(),
            fast_mode=fast_mode,
            critical_core_only=fast_mode,
        ),
    )
    result = evaluate(module, request)
    if analysis_request is not None or output_options.retain_analysis_inputs:
        result.mir_inputs.append(MirAnalysisInput(module, backend, symbols, request))
    if analysis_request is not None:
        _analyze_prediction(result, operator, analysis_request, source_path=source_path,
                            input_metadata={"dynamic_shape": dynamic_shape or {}}, output_dir=bottleneck_output_dir)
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
    bottleneck_analysis: dict | None = None,
    source_path: str | None = None,
    bottleneck_output_dir: str | Path | None = None,
    **simulate_kwargs,
) -> OperatorResult:
    """Predict operator latency from an operator class, instance, or DSL func.

    ``BasicOperator`` classes/instances (including DSL, TTIR and HiVM) use
    their normal ``run`` method. ``bottleneck_analysis=None`` disables analysis;
    an empty dict requests all registered analyzers. Context construction and
    MIR retention are internal. ``source_path`` identifies the original input
    when the model reads a temporary IR snapshot. Set ``bottleneck_output_dir``
    to persist the full report and return a compact summary with its file path.
    Engineering operators return kernel body latency, matching bare DSL
    functions through ``simulate_operator``. Their recorded launch overhead
    is added by the service API. Theoretical predictions include launch overhead.
    Registered names can be invoked with ``predict_operator(op_name="...")``.
    """

    analysis_request = (normalize_bottleneck_request(bottleneck_analysis)
                        if bottleneck_analysis is not None else None)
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

    if isinstance(operator, type) and issubclass(operator, BasicOperator):
        if op_input is None:
            op_input = _op_input_from_kwargs(simulate_kwargs)
        if isinstance(op_input, dict):
            op_input = _normalize_public_request_dict(op_input)
            op_input = operator.op_input_convert(op_input)
        operator = operator(op_input)
    if isinstance(operator, BasicOperator):
        if analysis_request is not None:
            # Isolate output policy without losing frontend-specific dynamic fields
            # (e.g. HiVM tensor_data) or mutating a caller's reusable instance.
            operator = copy(operator)
            operator.op_input = copy(operator.op_input)
            param = copy(operator.op_input.param) if operator.op_input.param is not None else OperatorExtraParam()
            param.output = replace(param.output, retain_analysis_inputs=True)
            operator.op_input.param = param
        result = operator.run()
        if operator.backend_type == BackendType.ENG:
            result.kernel_body_latency = result.latency
        else:
            finalize_kernel_launch_overhead(result, operator.backend_type)
        if analysis_request is not None:
            _analyze_prediction(result, operator, analysis_request, source_path=source_path,
                                output_dir=bottleneck_output_dir)
        return result
    return simulate_operator(operator, bottleneck_analysis=analysis_request,
                             source_path=source_path, bottleneck_output_dir=bottleneck_output_dir, **simulate_kwargs)


def predict_ttir(path, *, data_dir, entry=None, bindings=None, target=None, grid=None, tensor_inputs=None):
    """Predict a TTIR kernel using one TileOp calibration directory.

    The dataset supplies the hardware target. Pass launch arguments when needed
    to resolve dynamic TTIR. Event timings include the actual costmodel match.
    """
    data_dir = Path(data_dir).resolve()
    data = load_data(data_dir)
    measured_target = data.contract['target']
    if target is None:
        target = ArchName.from_value(measured_target.removeprefix('Ascend'))
    else:
        target = ArchName.from_value(target)
    if measured_target != 'Ascend' + target.value:
        raise ValueError('Calibration hardware conflicts with selected target')

    backend = resolve_backend(BackendConfig(
        target=BuiltinHardwareTarget(target),
        effective_program_count=math.prod(grid) if grid else 1,
        costmodel=CostModelSelection(suite=CostModelSuite.TRITON, fallback_suite=None, data_dir=data_dir),
    ))
    param = TTIRExtraParam(
        entry=entry, bindings=bindings or {}, grid=grid, tensor_inputs=tensor_inputs or {},
        output=OutputOptions(retain_trace=True, collect_pipe_utilization=True),
    )
    result = dict(target=target.value, raw_csv_sha256=data.csv_sha256, predicted_us=None)
    try:
        prediction = ttir_to_eng_sim(Path(path).read_text(encoding='utf-8'), backend, param=param)
    except (UnsupportedTTIR, UnsupportedTritonTileOp, MissingTritonCalibration, NoUsableCalibration, SDCMCostModelError) as error:
        # The SDCM evaluator attaches the original TileOp error as its cause.
        cause = error.__cause__ if isinstance(error, SDCMCostModelError) else error
        if isinstance(cause, MissingTritonCalibration):
            return dict(result, status='missing_calibration', reason=str(cause), missing={cause.spec['key']: cause.spec})
        if isinstance(cause, NoUsableCalibration):
            return dict(result, status='missing_calibration', reason=str(cause), missing={})
        if isinstance(cause, (UnsupportedTTIR, UnsupportedTritonTileOp)):
            return dict(result, status='unsupported_structure', reason=str(cause))
        raise

    finalize_kernel_launch_overhead(prediction, BackendType.ENG)
    return dict(result, status='approximation', predicted_us=prediction.latency,
                kernel_body_us=prediction.kernel_body_latency, kernel_launch_overhead_us=prediction.kernel_launch_overhead,
                components_us=dict(vec=prediction.aiv_vec_time, mte2=prediction.aiv_mte2_time, mte3=prediction.aiv_mte3_time),
                data_transfer_bytes=prediction.data_transfer, events=prediction.trace)


def _analyze_prediction(result, operator, request, *, source_path=None, input_metadata=None, output_dir=None):
    """Build backend-owned context; callers only consume the JSON-compatible report."""
    op_input = getattr(operator, "op_input", None)
    param = getattr(op_input, "param", None)
    input_type = "builtin_dsl"
    for kind, path_key in (("ttir", "ttir_path"), ("hivm_ir", "hivm_path")):
        path = getattr(param, path_key, None)
        if path:
            input_type = kind
            source_path = source_path or str(path)
            break
    if input_metadata is None:
        input_metadata = dict(vars(op_input)) if op_input is not None else {}
    context = BottleneckContext(
        prediction=result, input_type=input_type, source_path=source_path,
        operator=operator, input_metadata=input_metadata, mir_inputs=result.mir_inputs,
    )
    report = analyze_bottlenecks(context, request)
    result.bottleneck_analysis = (export_bottleneck_report(report, output_dir)
                                  if output_dir is not None else report)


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
    "predict_ttir",
    "register_operator",
    "simulate_operator",
]
