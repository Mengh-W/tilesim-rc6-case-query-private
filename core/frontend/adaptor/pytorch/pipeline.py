"""
End-to-end pipeline: PyTorch golden -> tilesim roofline prediction.

Usage:
    from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline

    # With real PyTorch model
    result = pt_to_roofline(model_fn=my_model, sample_inputs=[torch.randn(1024, 512)])

    # With mock graph (no torch needed, for testing)
    result = pt_to_roofline(mock_op="matmul")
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
        model_fn: PyTorch model callable (function or nn.Module). Requires torch.
        sample_inputs: Sample input tensors for tracing.
        mock_op: Use mock graph instead of real tracing. Options: 'matmul', 'add',
                 'flash_attn', 'ffn_swiglu', 'rms_norm'. No torch required.
        op_name: Name for the traced kernel.
        backend_config: tilesim BackendConfig (uses default if None).
        accelerator: Path to accelerator config yaml (default: 910B4).

    Returns:
        OperatorResult with latency and breakdown.
    """
    from core.frontend.adaptor.pytorch.tracer import create_mock_graph_example, NodeInfo

    if mock_op:
        node_list: list[NodeInfo] = create_mock_graph_example(mock_op)
    elif model_fn is not None:
        from core.frontend.adaptor.pytorch.tracer import trace_model
        node_list = trace_model(model_fn, sample_inputs)
    else:
        raise ValueError("Either mock_op or model_fn+sample_inputs must be provided")

    from core.frontend.adaptor.pytorch.ir_builder import build_ir
    build_result = build_ir(node_list, op_name=op_name)

    from core.backend.backend_entity.ir_to_entity import backend_entity_build
    backend_entity = backend_entity_build(
        build_result.kernel_ir,
        build_result.variable_ctx,
        task_kernel=False,
    )

    if backend_config is None:
        from core.common.backend_config import BackendConfig, EvalConfig, EvaluationType
        eval_config = EvalConfig(eval_method=EvaluationType.THEO_OPTIMAL_PIPE)
        eval_config.set_default_fit_param()
        backend_config = BackendConfig(
            accelerator=accelerator,
            eval_config=eval_config,
        )

    from core.backend.theoretical_costmodel.evaluation.theo_evaluation_dispatch import theo_eval_dispatch
    result = theo_eval_dispatch(
        backend_config,
        backend_entity.eval_ctx,
        backend_entity.op_list,
    )
    return result
