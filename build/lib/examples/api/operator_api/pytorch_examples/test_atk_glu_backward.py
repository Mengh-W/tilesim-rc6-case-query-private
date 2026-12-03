"""
ATK Golden 测试: GluBackward
来源: gdd/Aclnn/activation/aclnnGluBackward/gdd_exec_aclnnGluBackward.py
核心计算: chunk → sigmoid → mul → sub → mul → cat

使用方式:
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/test_atk_glu_backward.py
"""

import torch


def model(grad_out, input_x):
    """GLU backward: compute gradients for x and gate, concatenate."""
    x, gate = torch.chunk(input_x, 2, dim=-1)
    sig = torch.sigmoid(gate)
    grad_x = grad_out * sig
    grad_gate = (x - x * sig) * (grad_out * sig)
    return torch.cat([grad_x, grad_gate], dim=-1)


def get_inputs():
    return [
        torch.randn(2, 32, 64, dtype=torch.float16),
        torch.randn(2, 32, 128, dtype=torch.float16),
    ]
