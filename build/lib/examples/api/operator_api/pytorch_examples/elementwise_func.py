"""
Elementwise function example — 函数格式（无 nn.Module）。

使用方式：
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/elementwise_func.py

脚本格式：def model(*args) + def get_inputs()
    - model(): 任意 callable，接受 tensor 参数，返回 tensor
    - get_inputs(): 返回 list[Tensor] 作为仿真输入
"""

import torch


def model(x, y):
    """Elementwise: relu(x + y) * x"""
    return torch.relu(x + y) * x


def get_inputs():
    return [
        torch.randn(2, 32, 64, dtype=torch.float16),
        torch.randn(2, 32, 64, dtype=torch.float16),
    ]
