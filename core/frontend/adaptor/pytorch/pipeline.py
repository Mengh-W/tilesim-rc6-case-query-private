"""
End-to-end pipeline: PyTorch golden -> tilesim roofline prediction.

Usage:
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    result = pt_to_roofline(model_fn=my_model, sample_inputs=[torch.randn(1024, 512)])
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
    un_parallel_components: set = None,
) -> "OperatorResult":
    """
    Full pipeline: trace PyTorch model -> build IR -> evaluate roofline.

    Args:
        model_fn: PyTorch model callable (function or nn.Module).
        sample_inputs: Sample input tensors for tracing (keep small for speed).
        op_name: Name for the traced kernel.
        backend_config: tilesim BackendConfig (uses default if None).
        accelerator: Path to accelerator config yaml (default: 910B4).
        un_parallel_components: Set of component tuples (e.g. {(AIV_MTE2, AIV_MTE3)})
            that should NOT be modeled as parallel. Default: MTE2 and MTE3 not parallel
            (preserves ST calibration). Pass set() to make MTE2/MTE3 parallel.
    """
    from core.frontend.adaptor.pytorch.tracer import trace_model
    node_list, final_output_names = trace_model(model_fn, sample_inputs)

    from core.frontend.adaptor.pytorch.ir_builder import build_ir
    build_result = build_ir(node_list, op_name=op_name, final_output_names=final_output_names)

    from core.backend.backend_entity.ir_to_entity import backend_entity_build
    backend_entity = backend_entity_build(
        build_result.kernel_ir, build_result.variable_ctx, task_kernel=False,
    )

    config = backend_config or _default_backend_config(accelerator)

    from core.backend.theoretical_costmodel.evaluation.theo_evaluation_dispatch import theo_eval_dispatch
    return theo_eval_dispatch(config, backend_entity.eval_ctx, backend_entity.op_list,
                                un_parallel_components=un_parallel_components)


def _default_backend_config(accelerator):
    """Create a default BackendConfig for theoretical optimal pipeline evaluation."""
    from core.common.backend_config import BackendConfig, EvalConfig, EvaluationType
    eval_config = EvalConfig(eval_method=EvaluationType.THEO_OPTIMAL_PIPE)
    eval_config.set_default_fit_param()
    return BackendConfig(accelerator=accelerator, eval_config=eval_config)
