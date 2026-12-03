"""
PyTorch Adaptor — build tilesim models from torch.export ATen FX Graphs.

Quick start:
    from core.frontend.adaptor.pytorch import pt_to_roofline
    result = pt_to_roofline(model_fn=my_model, sample_inputs=[...])
    print(f"Latency: {result.latency:.2f} us")

The default frontend is torch.export. Use frontend="legacy_fx" only for the
old symbolic_trace/concrete-trace compatibility path.

See docs/guides/frontend_adaptor_guide.md for full documentation.
"""

from core.frontend.adaptor.pytorch.pipeline import (
    evaluate_mir_roofline,
    pt_to_mir,
    pt_to_roofline,
)
from core.frontend.adaptor.pytorch.custom_op_registry import register_custom_op_reference
