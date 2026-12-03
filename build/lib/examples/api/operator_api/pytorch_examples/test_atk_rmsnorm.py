"""
ATK Golden 测试: RmsNorm
来源: gdd/Aclnn/norm/aclnnRmsNorm/gdd_exec_aclnnRmsNorm.py
核心计算: pow(x,2) → mean → rsqrt → mul → mul(gamma)

使用方式:
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/test_atk_rmsnorm.py
"""

import torch


def model(x, gamma):
    """RmsNorm: y = x * rsqrt(mean(x^2) + eps) * gamma"""
    eps = 1e-6
    variance = torch.mean(torch.pow(x, 2), dim=-1, keepdim=True)
    rstd = torch.rsqrt(variance + eps)
    result = x * rstd
    output = result * gamma
    return output


def get_inputs():
    return [
        torch.randn(2, 32, 64, dtype=torch.float16),
        torch.randn(64, dtype=torch.float16),
    ]
