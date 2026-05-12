"""
PyTorch Adaptor — Auto-generate tilesim theoretical model from PyTorch code.

Traces PyTorch computation graphs (via torch.fx) and maps them to tilesim
KernelIR for roofline performance estimation on Ascend NPU.

Quick start:
    from core.frontend.adaptor.pytorch import pt_to_roofline
    result = pt_to_roofline(model_fn=my_model, sample_inputs=[...])
    print(f"Latency: {result.latency:.2f} us")

Script format (for CLI --script):
    The target .py file MUST expose:

    1. class Model(nn.Module):
           def forward(self, *args) -> Tensor:
               ...

    2. def get_inputs() -> list[Tensor]:
           ...

    Example:
        import torch
        import torch.nn as nn

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(64, 32, bias=False)

            def forward(self, x):
                return self.linear(x)

        def get_inputs():
            return [torch.randn(2, 64, dtype=torch.float16)]

    Then run:
        python tools/pt_to_ir/run.py --script path/to/your_model.py

Supported ops:
    See core/frontend/adaptor/pytorch/op_mapper.py for the full mapping table.
    Any op NOT in the table will raise a ValueError — you must add the mapping
    before the tool can process your model.

CLI usage:
    # Evaluate a PyTorch script
    python tools/pt_to_ir/run.py --script my_model.py

    # Verify pipeline without torch installed
    python tools/pt_to_ir/run.py --mock
"""

from core.frontend.adaptor.pytorch.pipeline import pt_to_roofline
