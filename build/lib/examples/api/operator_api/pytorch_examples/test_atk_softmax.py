"""
ATK Golden 测试: Softmax
来源: gdd/Aclnn/activation/aclnnSoftmax/function_softmax.py
核心计算: softmax(x, dim)

使用方式:
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/test_atk_softmax.py
"""

import torch
import torch.nn.functional as F


def model(x):
    return F.softmax(x, dim=-1)


def get_inputs():
    return [torch.randn(2, 32, 64, dtype=torch.float16)]
