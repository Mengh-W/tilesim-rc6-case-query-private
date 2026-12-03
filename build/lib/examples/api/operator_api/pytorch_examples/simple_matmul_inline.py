"""
Simple matmul example — 自由格式（无 class Model 也无 def model）。

使用方式：
    python -m examples.api.operator_api.pytorch_examples.main \
        --script examples/api/operator_api/pytorch_examples/simple_matmul_inline.py \
        --entry compute \
        --inputs-spec 2,64,512:f16 2,512,256:f16

脚本格式：通过 --entry 指定入口函数名，--inputs-spec 指定输入 tensor 规格。
    --entry: 脚本中的任意 callable 名称
    --inputs-spec: 每个输入 tensor 的 shape:dtype，空格分隔
"""

import torch


def compute(a, b):
    """Simple matrix multiplication."""
    return torch.matmul(a, b)
