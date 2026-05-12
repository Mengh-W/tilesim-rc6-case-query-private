"""
PyTorch Adaptor — Auto-generate tilesim theoretical model from PyTorch code.

Quick start:
    from core.frontend.adaptor.pytorch import pt_to_roofline
    result = pt_to_roofline(model_fn=my_model, sample_inputs=[...])
    print(f"Latency: {result.latency:.2f} us")

Script format (for CLI --script):
    The target .py file MUST expose:

    1. class Model(nn.Module):
           def forward(self, *args) -> Tensor: ...
    2. def get_inputs() -> list[Tensor]: ...

CLI usage:
    python -m examples.api.operator_api.pytorch_examples.main --script my_model.py

See docs/PYTORCH_ADAPTOR.md for full documentation.
"""

from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline
