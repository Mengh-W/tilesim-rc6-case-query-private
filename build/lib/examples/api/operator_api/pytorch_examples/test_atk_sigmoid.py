"""
ATK Golden 测试: Sigmoid
来源: gdd/Aclnn/activation/aclnnSigmoid/executor_ascend_sigmoid.py
核心计算: sigmoid(x)

使用方式:
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/test_atk_sigmoid.py
"""

import torch


def model(x):
    return torch.sigmoid(x)


def get_inputs():
    return [torch.randn(2, 32, 64, dtype=torch.float16)]
