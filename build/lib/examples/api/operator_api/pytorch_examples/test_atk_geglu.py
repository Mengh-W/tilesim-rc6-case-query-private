"""
ATK Golden 测试: GeGlu
来源: gdd/Aclnn/activation/aclnnGeGlu/gdd_exec_aclnnGeGlu.py
核心计算: chunk(x,2) → gelu(gate) → x * gelu(gate)

使用方式:
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/test_atk_geglu.py
"""

import torch
import torch.nn.functional as F


def model(x):
    """GeGlu: split into x and gate, return x * gelu(gate)"""
    x_val, gate = torch.chunk(x, 2, dim=-1)
    return x_val * F.gelu(gate)


def get_inputs():
    return [torch.randn(2, 32, 128, dtype=torch.float16)]
