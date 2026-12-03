"""
End-to-end pipeline: PyTorch golden -> tilesim roofline prediction.

Usage:
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    result = pt_to_roofline(model_fn=my_model, sample_inputs=[torch.empty(1024, 512, device="meta")])
"""

import sys
import os
import time
import copy
from typing import Any, Callable
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))

from core.arch import ArchName, BuiltinHardwareTarget, HardwareTarget
from core.common.backend_config import BackendConfig, EvalConfig, resolve_backend
from dataclasses import dataclass


@dataclass
class TheoFrontendConfig:
    """理论链路专属的前端/trace 参数包。

    这些开关只影响 pytorch→theo 的 trace/映射阶段（export vs legacy、分解、
    容错、评估器并行建模），与后端硬件目标无关，因此不放进 BackendConfig。
    """

    # unmapped op 容错：True 抛错，False 跳过并告警（lenient mode）
    strict: bool = True
    # "export"（默认，torch.export ATen FX Graph）或 "legacy_fx"
    frontend: str = "export"
    # Decomposition mode: "none", "aten", "core_aten", "custom"
    decomposition: str = "none"
    decomposition_table: dict | None = None
    custom_op_references: dict | None = None
    dynamic_shapes = None
    export_strict: bool = True
    # export 失败时回退 legacy FX tracer 并记录 fallback_reason
    fallback_to_legacy_fx: bool = True
    dump_exported_graph: str | None = None
    # Automatically compress structurally regular Python range loops before
    # torch.export/FX unrolls them. "auto" falls back to a full trace when the
    # bounded graph variants cannot prove a stable repeated body.
    loop_handling: str = "auto"  # "auto", "off", or "force"
    loop_min_trip_count: int = 16
    # 评估器行为：不应建模为并行的组件对集合（如 {(AIV_MTE2, AIV_MTE3)}）。
    # 默认 None 保持 MTE2/MTE3 不并行（ST 标定口径）。
    un_parallel_components: set = None
    # 输出白盒 review CSV，用于人工检查 torch/mapping/tileop/memory/sum 链路。
    export_whitebox_review: bool = False
    whitebox_review_dir: str | None = None
    whitebox_review_filename: str = "whitebox_review.csv"


@dataclass
class PtMirResult:
    """Reusable PyTorch frontend result.

    Keeping the built MIR and frontend diagnostics together lets callers derive
    several metrics (roofline latency, FLOPs, audit data) without tracing the
    same PyTorch graph again.
    """

    build_result: Any
    frontend_report: dict
    fx_aten_extract_s: float = 0.0
    mir_build_s: float = 0.0
    loop_projection: Any = None
    node_list: list | None = None
    final_output_names: list[str] | None = None
    op_name: str = "pt_golden"
    export_whitebox_review: bool = False
    whitebox_review_dir: str | None = None
    whitebox_review_filename: str = "whitebox_review.csv"
    strict: bool = True

    @property
    def module(self):
        return self.build_result.module


@dataclass
class LoopProjection:
    trip_count: int
    second_build_result: Any
    last_build_result: Any = None
    has_distinct_tail: bool = False
    diagnostics: dict = None


def pt_to_mir(
    model_fn: Callable,
    sample_inputs: list,
    op_name: str = "pt_golden",
    theo_frontend_config: TheoFrontendConfig | None = None,
) -> PtMirResult:
    """Trace a PyTorch callable once and build reusable TS-MIR."""
    tfc = theo_frontend_config or TheoFrontendConfig()
    if tfc.loop_handling not in {"auto", "off", "force"}:
        raise ValueError("loop_handling must be one of: auto, off, force")

    from core.frontend.adaptor.pytorch.semantic_trace_adapter import (
        adapt_model_for_theoretical_trace,
    )
    model_fn, semantic_adapter = adapt_model_for_theoretical_trace(
        model_fn, sample_inputs,
    )

    if tfc.loop_handling != "off":
        compressed = _try_auto_loop_trace(
            model_fn, sample_inputs, op_name, tfc,
        )
        if compressed is not None:
            if semantic_adapter is not None:
                compressed.frontend_report["semantic_adapter"] = semantic_adapter
            return compressed
        if tfc.loop_handling == "force":
            raise RuntimeError(
                "loop_handling='force' requested, but no stable compressible "
                "range loop was found"
            )

    result = _trace_and_build(model_fn, sample_inputs, op_name, tfc)
    if semantic_adapter is not None:
        result.frontend_report["semantic_adapter"] = semantic_adapter
    return result


def _trace_and_build(
    model_fn, sample_inputs, op_name, tfc, retain_nodes: bool = False,
) -> PtMirResult:
    frontend_report: dict = {}
    trace_start = time.perf_counter()
    node_list, final_output_names = _trace(
        model_fn, sample_inputs, tfc.frontend, tfc.decomposition, tfc.decomposition_table,
        tfc.custom_op_references, tfc.dynamic_shapes, tfc.export_strict,
        tfc.fallback_to_legacy_fx, tfc.dump_exported_graph, frontend_report,
    )
    fx_aten_extract_s = time.perf_counter() - trace_start

    from core.frontend.adaptor.pytorch.ir_builder import build_mir
    mir_start = time.perf_counter()
    build_result = build_mir(
        node_list,
        op_name=op_name,
        final_output_names=final_output_names,
        strict=tfc.strict,
    )
    if retain_nodes or tfc.export_whitebox_review:
        # Kept for bounded-loop validation or explicit whitebox export.  The
        # normal no-export path does not retain the full NodeInfo list.
        build_result._auto_loop_nodes = node_list
    mir_build_s = time.perf_counter() - mir_start
    return PtMirResult(
        build_result=build_result,
        frontend_report=frontend_report,
        fx_aten_extract_s=fx_aten_extract_s,
        mir_build_s=mir_build_s,
        node_list=node_list if tfc.export_whitebox_review else None,
        final_output_names=final_output_names if tfc.export_whitebox_review else None,
        op_name=op_name,
        export_whitebox_review=tfc.export_whitebox_review,
        whitebox_review_dir=tfc.whitebox_review_dir,
        whitebox_review_filename=tfc.whitebox_review_filename,
        strict=tfc.strict,
    )


def _try_auto_loop_trace(model_fn, sample_inputs, op_name, tfc):
    """Trace bounded loop variants and retain them only after structural proof."""
    from core.frontend.adaptor.pytorch.loop_compression import (
        discover_auto_loop,
        node_signature,
        repeated_increment_is_stable,
        repeated_region_is_stable,
    )
    from core.frontend.adaptor.pytorch.tracer import _as_module

    model = _as_module(model_fn, sample_inputs)
    plan = discover_auto_loop(
        model, sample_inputs, min_trip_count=tfc.loop_min_trip_count,
    )
    if plan is None:
        return None

    variant_config = copy.copy(tfc)
    variant_config.loop_handling = "off"
    try:
        first = _trace_and_build(
            plan.one_iteration_model, sample_inputs, op_name, variant_config,
            retain_nodes=True,
        )
        second = _trace_and_build(
            plan.two_iteration_model, sample_inputs, op_name, variant_config,
            retain_nodes=True,
        )
        third = _trace_and_build(
            plan.three_iteration_model, sample_inputs, op_name, variant_config,
            retain_nodes=True,
        )
        last = _trace_and_build(
            plan.last_iteration_model, sample_inputs, op_name, variant_config,
            retain_nodes=True,
        )
    except Exception:
        return None

    first_nodes = first.build_result._auto_loop_nodes
    second_nodes = second.build_result._auto_loop_nodes
    third_nodes = third.build_result._auto_loop_nodes
    last_nodes = last.build_result._auto_loop_nodes
    stable, diagnostics = repeated_region_is_stable(
        first_nodes, second_nodes,
        invocation_count=plan.invocation_count,
    )
    if not stable:
        return None
    if not repeated_increment_is_stable(
        first_nodes, second_nodes, third_nodes,
        invocation_count=plan.invocation_count,
    ):
        return None
    frontends = {
        first.frontend_report.get("frontend"),
        second.frontend_report.get("frontend"),
        third.frontend_report.get("frontend"),
    }
    if len(frontends) != 1:
        return None

    has_distinct_tail = (
        [node_signature(node) for node in first_nodes]
        != [node_signature(node) for node in last_nodes]
    )
    diagnostics.update({
        "detected": True,
        "compressed": True,
        "trip_count": plan.trip_count,
        "invocation_count": plan.invocation_count,
        "nesting_depth": plan.nesting_depth,
        "source_line": plan.source_line,
        "induction_variable": plan.induction_variable,
        "has_distinct_tail": has_distinct_tail,
        "state_transfer_policy": "conservative_per_iteration",
    })
    first.frontend_report["auto_loop"] = diagnostics
    first.fx_aten_extract_s += (
        second.fx_aten_extract_s + third.fx_aten_extract_s + last.fx_aten_extract_s
    )
    first.mir_build_s += (
        second.mir_build_s + third.mir_build_s + last.mir_build_s
    )
    first.loop_projection = LoopProjection(
        trip_count=plan.trip_count,
        second_build_result=second.build_result,
        last_build_result=last.build_result if has_distinct_tail else None,
        has_distinct_tail=has_distinct_tail,
        diagnostics=diagnostics,
    )
    return first


def evaluate_mir_roofline(
    mir_result: PtMirResult,
    backend_config: BackendConfig | None = None,
    target: HardwareTarget | None = None,
) -> "OperatorResult":
    """Evaluate an already-built PyTorch MIR without repeating FX tracing."""
    config = backend_config or _default_backend_config(
        target or BuiltinHardwareTarget(ArchName.N910B3)
    )
    backend = resolve_backend(config)

    from core.pipeline.tilesim_theo.dsl_to_theo_sim import mir_module_to_theo_sim
    result = mir_module_to_theo_sim(mir_result.module, backend)
    if mir_result.loop_projection is not None:
        projection = mir_result.loop_projection
        second = mir_module_to_theo_sim(
            projection.second_build_result.module, backend,
        )
        last = None
        if projection.has_distinct_tail and projection.last_build_result is not None:
            last = mir_module_to_theo_sim(
                projection.last_build_result.module, backend,
            )
        result = _project_loop_result(
            result, second, projection.trip_count, last=last,
            diagnostics=projection.diagnostics,
            aiv_mte23_parallel=backend.eval_config.aiv_mte23_parallel,
        )
    if mir_result.export_whitebox_review:
        if mir_result.node_list is None:
            raise RuntimeError("whitebox review export requires retained PyTorch NodeInfo")
        from core.frontend.adaptor.pytorch.whitebox_review import export_whitebox_review_csv
        review_path = export_whitebox_review_csv(
            mir_result.node_list,
            op_name=mir_result.op_name,
            backend=backend,
            cost_records=(getattr(result, "tuning_result", {}) or {}).get("whitebox_costmodel", []),
            final_output_names=mir_result.final_output_names,
            strict=mir_result.strict,
            path=_whitebox_review_path(
                mir_result.op_name,
                mir_result.whitebox_review_dir,
                mir_result.whitebox_review_filename,
            ),
        )
        result.whitebox_review_path = str(review_path)
    # 与 op_latency_predict API 语义对齐：快照 kernel_body_latency 并叠加
    # kernel launch 开销（record 已在 mir_module_to_theo_sim 内完成）。
    from core.common.entity import BackendType
    from core.pipeline.kernel_launch import finalize_kernel_launch_overhead
    result = finalize_kernel_launch_overhead(result, BackendType.THEO)
    result.frontend_report = mir_result.frontend_report
    return result


_LOOP_PRIMITIVE_TIME_FIELDS = (
    "aic_cube_time", "aic_mte2_time", "aic_mte1_time", "aic_fixpipe_time",
    "aiv_vec_time", "aiv_mte2_time", "aiv_mte3_time",
)


def _project_scalar(first, second, trip_count, last=None):
    """Project base + repeated body, replacing the final body when it is a tail."""
    anchor = first if last is None else last
    value = anchor + (trip_count - 1) * (second - first)
    # Tiny negative differences can arise from floating-point accumulation in
    # the backend; substantial instability is already rejected structurally.
    return max(0.0, value)


def _project_mapping(first, second, trip_count, last=None):
    first = first or {}
    second = second or {}
    last = last or ({} if last is not None else None)
    keys = set(first) | set(second)
    if last is not None:
        keys |= set(last)
    return {
        key: _project_scalar(
            float(first.get(key, 0.0)),
            float(second.get(key, 0.0)),
            trip_count,
            None if last is None else float(last.get(key, 0.0)),
        )
        for key in keys
    }


def _project_loop_result(
    first, second, trip_count, last=None, diagnostics=None,
    aiv_mte23_parallel=False,
):
    from core.pipeline.basic_operator import OperatorResult
    from core.backend.theoretical_costmodel.evaluation.roofline_eval import (
        aggregate_aiv_time,
    )

    projected = OperatorResult()
    for field in _LOOP_PRIMITIVE_TIME_FIELDS:
        setattr(projected, field, _project_scalar(
            float(getattr(first, field, 0.0) or 0.0),
            float(getattr(second, field, 0.0) or 0.0),
            trip_count,
            None if last is None else float(getattr(last, field, 0.0) or 0.0),
        ))
    projected.aic_time = max(
        projected.aic_cube_time,
        projected.aic_mte2_time,
        projected.aic_mte1_time,
        projected.aic_fixpipe_time,
    )
    projected.aiv_time = aggregate_aiv_time(
        projected.aiv_vec_time,
        projected.aiv_mte2_time,
        projected.aiv_mte3_time,
        mte23_parallel=aiv_mte23_parallel,
    )
    projected.latency = max(projected.aic_time, projected.aiv_time)
    projected.data_transfer = _project_mapping(
        first.data_transfer, second.data_transfer, trip_count,
        None if last is None else last.data_transfer,
    )
    projected.small_pkt_transfer = _project_mapping(
        first.small_pkt_transfer, second.small_pkt_transfer, trip_count,
        None if last is None else last.small_pkt_transfer,
    )
    projected.aic_cycles = int(round(_project_scalar(
        first.aic_cycles, second.aic_cycles, trip_count,
        None if last is None else last.aic_cycles,
    )))
    projected.aiv_cycles = int(round(_project_scalar(
        first.aiv_cycles, second.aiv_cycles, trip_count,
        None if last is None else last.aiv_cycles,
    )))
    # All bounded variants describe one kernel, so launch overhead is charged
    # once after the projected body is assembled.
    projected.kernel_launch_overhead = first.kernel_launch_overhead
    projected.tuning_result = dict(first.tuning_result or {})
    projected.tuning_result["auto_loop"] = dict(diagnostics or {})
    return projected


def count_mir_flops(mir_result: PtMirResult, arc):
    """Count FLOPs, projecting an automatically compressed loop when present."""
    from core.backend.theoretical_costmodel.logical_graph.mir_to_logical_graph import (
        mir_to_logical_graph,
    )
    from core.backend.tile_op_costmodel.flops import GraphFlopsReport, count_graph_flops

    def count(build_result):
        return count_graph_flops(mir_to_logical_graph(build_result.module), arc)

    first = count(mir_result.build_result)
    projection = mir_result.loop_projection
    if projection is None:
        return first
    second = count(projection.second_build_result)
    last = count(projection.last_build_result) if projection.has_distinct_tail else None
    report = GraphFlopsReport()
    for field in ("tileop_count", "cube_flops", "cube_macs", "cube_fractal_work_units"):
        value = _project_scalar(
            float(getattr(first, field)), float(getattr(second, field)),
            projection.trip_count,
            None if last is None else float(getattr(last, field)),
        )
        setattr(report, field, int(round(value)) if field == "tileop_count" else value)
    report.dispatch_errors = list(dict.fromkeys(
        list(first.dispatch_errors)
        + list(second.dispatch_errors)
        + ([] if last is None else list(last.dispatch_errors))
    ))
    return report


def pt_to_roofline(
    model_fn: Callable,
    sample_inputs: list,
    op_name: str = "pt_golden",
    backend_config: BackendConfig | None = None,
    target: HardwareTarget | None = None,
    theo_frontend_config: TheoFrontendConfig | None = None,
) -> "OperatorResult":
    """
    Full pipeline: trace PyTorch model -> build TS-MIR -> evaluate roofline.

    Args:
        model_fn: PyTorch model callable (function or nn.Module).
        sample_inputs: Sample input tensors for tracing (only shape/dtype used).
        op_name: Name for the traced kernel.
        backend_config: tilesim BackendConfig (target/accelerator 二选一；
            None 时用 target 或内置 910B3 默认).
        target: 便捷硬件目标（backend_config 已带 target 时忽略）.
        theo_frontend_config: 理论链路前端参数包（None 时全默认，详见
            TheoFrontendConfig 各字段注释：strict/frontend/decomposition/
            decomposition_table/custom_op_references/dynamic_shapes/export_strict/
            fallback_to_legacy_fx/dump_exported_graph/un_parallel_components/
            export_whitebox_review/whitebox_review_dir/whitebox_review_filename）.

    Returns:
        OperatorResult with ``frontend_report`` attached (frontend diagnostics:
        chosen frontend, fallback reason, per-op support levels / approx reasons).
    """
    tfc = copy.copy(theo_frontend_config) if theo_frontend_config is not None else TheoFrontendConfig()
    mir_result = pt_to_mir(
        model_fn=model_fn,
        sample_inputs=sample_inputs,
        op_name=op_name,
        theo_frontend_config=tfc,
    )
    return evaluate_mir_roofline(
        mir_result,
        backend_config=backend_config,
        target=target,
    )


def _trace(model_fn, sample_inputs, frontend, decomposition, decomposition_table,
          custom_op_references, dynamic_shapes, export_strict, fallback_to_legacy_fx,
          dump_exported_graph, frontend_report):
    """Return (node_list, final_output_names) using the selected frontend."""
    if frontend == "legacy_fx":
        from core.frontend.adaptor.pytorch.tracer import trace_model
        node_list, _final_names = trace_model(model_fn, sample_inputs)
        frontend_report["frontend"] = "legacy_fx"
        return node_list, None

    if frontend == "export":
        from core.frontend.adaptor.pytorch.export_fx_graph import export_fx_graph_model
        try:
            node_list, final_output_names, report = export_fx_graph_model(
                model_fn,
                sample_inputs,
                decomposition=decomposition,
                decomposition_table=decomposition_table,
                custom_op_references=custom_op_references,
                dynamic_shapes=dynamic_shapes,
                export_strict=export_strict,
                dump_exported_graph=dump_exported_graph,
            )
            frontend_report.update(report)
            return node_list, final_output_names
        except Exception as exc:
            if not fallback_to_legacy_fx:
                raise
            from core.frontend.adaptor.pytorch.tracer import trace_model
            node_list, _final_names = trace_model(model_fn, sample_inputs)
            frontend_report.update({
                "frontend": "legacy_fx",
                "fallback_from": "export",
                "fallback_reason": f"{type(exc).__name__}: {exc}",
            })
            return node_list, None

    raise ValueError("frontend must be one of: export, legacy_fx")


def _default_backend_config(target: HardwareTarget) -> BackendConfig:
    """Create a default BackendConfig for theoretical optimal pipeline evaluation."""
    return BackendConfig(target=target, eval_config=EvalConfig())


def _whitebox_review_path(op_name: str, output_dir: str | None, filename: str) -> Path:
    if output_dir is not None:
        path = Path(output_dir) / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        return path
    from core.common.output_path import get_op_output_path
    return get_op_output_path(op_name, filename)
