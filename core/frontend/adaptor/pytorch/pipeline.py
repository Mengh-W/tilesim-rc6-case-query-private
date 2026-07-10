"""
End-to-end pipeline: PyTorch golden -> tilesim roofline prediction.

Usage:
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    result = pt_to_roofline(model_fn=my_model, sample_inputs=[torch.empty(1024, 512, device="meta")])
"""

import sys
import os
from typing import Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def pt_to_roofline(
    model_fn: Callable,
    sample_inputs: list,
    op_name: str = "pt_golden",
    backend_config=None,
    accelerator: str = "core/config/arc_config/910B4/910B4.yaml",
    strict: bool = True,
    un_parallel_components: set = None,
    effective_program_count: int | None = None,
    frontend: str = "export",
    decomposition: str = "none",
    decomposition_table: dict | None = None,
    custom_op_references: dict | None = None,
    dynamic_shapes=None,
    export_strict: bool = True,
    fallback_to_legacy_fx: bool = True,
    dump_exported_graph: str | None = None,
) -> "OperatorResult":
    """
    Full pipeline: trace PyTorch model -> build IR -> evaluate roofline.

    Args:
        model_fn: PyTorch model callable (function or nn.Module).
        sample_inputs: Sample input tensors for tracing. Only shape/dtype are used;
            tensor inputs are converted to meta tensors to avoid real allocation.
        op_name: Name for the traced kernel.
        backend_config: tilesim BackendConfig (uses default if None).
        accelerator: Path to accelerator config yaml (default: 910B4).
        strict: If True (default), raises ValueError for unmapped ops.
                If False, skips unknown ops with a warning (lenient mode).
        un_parallel_components: Set of component tuples (e.g. {(AIV_MTE2, AIV_MTE3)})
            that should NOT be modeled as parallel. Default: MTE2 and MTE3 not parallel
            (preserves ST calibration). Pass set() to make MTE2/MTE3 parallel.
        effective_program_count: Optional number of independent device programs
            launched by a fused custom op. When provided for Ascend, the evaluator
            caps AIV cores to this count and keeps AIV/AIC = 2.
        frontend: "export" (default) uses torch.export ATen FX Graph.
            "legacy_fx" keeps the old symbolic_trace/concrete_trace path.
        decomposition: Decomposition mode for ExportedProgram:
            "none", "aten", "core_aten", or "custom".
        decomposition_table: Custom decomposition table when decomposition="custom".
        custom_op_references: Optional mapping from custom op target to a
            PyTorch reference implementation.
        dynamic_shapes: Optional dynamic shape constraints passed to torch.export.export.
        export_strict: Passed to torch.export.export(strict=...).
        fallback_to_legacy_fx: If True, an export failure falls back to the
            legacy FX/concrete tracer and records the reason in frontend_report.
        dump_exported_graph: Optional directory for exported ATen graph debug artifacts.
    """
    frontend_report = {}
    if frontend == "legacy_fx":
        node_list, final_output_names, frontend_report = _trace_legacy_fx(model_fn, sample_inputs)
    elif frontend == "export":
        from core.frontend.adaptor.pytorch.export_fx_graph import export_fx_graph_model
        try:
            node_list, final_output_names, frontend_report = export_fx_graph_model(
                model_fn,
                sample_inputs,
                decomposition=decomposition,
                decomposition_table=decomposition_table,
                custom_op_references=custom_op_references,
                dynamic_shapes=dynamic_shapes,
                export_strict=export_strict,
                dump_exported_graph=dump_exported_graph,
            )
        except Exception as exc:
            if not fallback_to_legacy_fx:
                raise
            node_list, final_output_names, frontend_report = _trace_legacy_fx(model_fn, sample_inputs)
            frontend_report.update({
                "fallback_from": "export",
                "fallback_reason": f"{type(exc).__name__}: {exc}",
            })
    else:
        raise ValueError("frontend must be one of: export, legacy_fx")

    from core.frontend.adaptor.pytorch.ir_builder import build_ir
    build_result = build_ir(
        node_list, op_name=op_name, final_output_names=final_output_names, strict=strict,
    )

    from core.backend.backend_entity.ir_to_entity import backend_entity_build
    backend_entity = backend_entity_build(
        build_result.kernel_ir, build_result.variable_ctx, task_kernel=False,
    )

    config = backend_config or _default_backend_config(accelerator)
    effective_program_count = _resolve_effective_program_count(model_fn, effective_program_count)
    if effective_program_count is not None:
        _apply_effective_program_count(config, effective_program_count)

    from core.backend.theoretical_costmodel.evaluation.theo_evaluation_dispatch import theo_eval_dispatch
    pred = theo_eval_dispatch(config, backend_entity.eval_ctx, backend_entity.op_list,
                              un_parallel_components=un_parallel_components)
    pred.skipped_ops = list(dict.fromkeys(build_result.skipped_ops))
    frontend_report["mapping_records"] = build_result.mapping_records
    frontend_report["approximate_ops"] = [
        record for record in build_result.mapping_records
        if record.get("support_level") == "approx"
    ]
    frontend_report["frontend_only_ops"] = [
        record for record in build_result.mapping_records
        if record.get("support_level") == "frontend_only"
    ]
    pred.frontend_report = frontend_report
    return pred


def _default_backend_config(accelerator):
    """Create a default BackendConfig for theoretical optimal pipeline evaluation."""
    from core.common.backend_config import BackendConfig, EvalConfig, EvaluationType
    eval_config = EvalConfig(eval_method=EvaluationType.THEO_OPTIMAL_PIPE)
    eval_config.set_default_fit_param()
    return BackendConfig(accelerator=accelerator, eval_config=eval_config)


def _trace_legacy_fx(model_fn, sample_inputs):
    """Run the legacy symbolic/concrete tracer without defeating concrete fallback."""
    from core.frontend.adaptor.pytorch.tracer import trace_model
    node_list, final_output_names = trace_model(model_fn, sample_inputs)
    return node_list, final_output_names, {"frontend": "legacy_fx"}


def _resolve_effective_program_count(model_fn, effective_program_count):
    if effective_program_count is not None:
        return effective_program_count
    return getattr(model_fn, "__tilesim_effective_program_count__", None)


def _apply_effective_program_count(config, effective_program_count: int):
    if effective_program_count <= 0:
        raise ValueError("effective_program_count must be positive")

    from core.config.arc_spec import load_arc_config

    arc_config = load_arc_config(config.accelerator)
    aiv_core = min(arc_config.core_config.vec_core_num, effective_program_count)
    if aiv_core > 1 and aiv_core % 2 != 0:
        aiv_core -= 1
    config.aiv_core_num = max(1, aiv_core)
    config.aic_core_num = max(1, min(arc_config.core_config.cube_core_num, config.aiv_core_num // 2))


def _to_meta_inputs(sample_inputs):
    """Keep only tensor shape/dtype metadata for THEO prediction."""
    import torch
    meta_inputs = []
    for inp in sample_inputs:
        if torch.is_tensor(inp) and inp.device.type != "meta":
            meta_inputs.append(torch.empty(tuple(inp.shape), dtype=inp.dtype, device="meta"))
        else:
            meta_inputs.append(inp)
    return meta_inputs
