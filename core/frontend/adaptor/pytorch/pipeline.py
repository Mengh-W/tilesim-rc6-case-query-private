"""
End-to-end pipeline: PyTorch golden -> tilesim roofline prediction.

Usage:
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    result = pt_to_roofline(model_fn=my_model, sample_inputs=[torch.randn(1024, 512)])
    result = pt_to_roofline(mock_op="matmul")  # no torch needed
"""

import sys
import os
from typing import Optional, Callable

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))


def pt_to_roofline(
    model_fn: Optional[Callable] = None,
    sample_inputs: Optional[list] = None,
    mock_op: Optional[str] = None,
    op_name: str = "pt_golden",
    backend_config=None,
    accelerator: str = "core/config/arc_config/910B4/910B4.yaml",
) -> "OperatorResult":
    """
    Full pipeline: trace PyTorch model -> build IR -> evaluate roofline.

    Args:
        model_fn: PyTorch model callable (function or nn.Module).
        sample_inputs: Sample input tensors for tracing.
        mock_op: Use mock graph (no torch). Options: matmul, add, flash_attn, etc.
        op_name: Name for the traced kernel.
        backend_config: tilesim BackendConfig (uses default if None).
        accelerator: Path to accelerator config yaml (default: 910B4).
    """
    node_list = _resolve_node_list(mock_op, model_fn, sample_inputs)

    from core.frontend.adaptor.pytorch.ir_builder import build_ir
    build_result = build_ir(node_list, op_name=op_name)

    from core.backend.backend_entity.ir_to_entity import backend_entity_build
    backend_entity = backend_entity_build(
        build_result.kernel_ir, build_result.variable_ctx, task_kernel=False,
    )

    config = backend_config or _default_backend_config(accelerator)

    from core.backend.theoretical_costmodel.evaluation.theo_evaluation_dispatch import theo_eval_dispatch
    return theo_eval_dispatch(config, backend_entity.eval_ctx, backend_entity.op_list)


def _resolve_node_list(mock_op, model_fn, sample_inputs):
    """Get NodeInfo list from either mock or real PyTorch trace."""
    from core.frontend.adaptor.pytorch.tracer import create_mock_graph_example, NodeInfo
    if mock_op:
        return create_mock_graph_example(mock_op)
    if model_fn is not None:
        from core.frontend.adaptor.pytorch.tracer import trace_model
        return trace_model(model_fn, sample_inputs)
    raise ValueError("Either mock_op or model_fn+sample_inputs must be provided")


def _default_backend_config(accelerator):
    """Create a default BackendConfig for theoretical optimal pipeline evaluation."""
    from core.common.backend_config import BackendConfig, EvalConfig, EvaluationType
    eval_config = EvalConfig(eval_method=EvaluationType.THEO_OPTIMAL_PIPE)
    eval_config.set_default_fit_param()
    return BackendConfig(accelerator=accelerator, eval_config=eval_config)
