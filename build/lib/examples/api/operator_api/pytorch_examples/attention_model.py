"""
Multi-Head Attention — PyTorch adaptor 示例模型。

本文件展示了 PyTorch adaptor 要求的脚本格式：
  1. class Model(nn.Module) — 实现 forward()
  2. def get_inputs()       — 返回输入 tensor 列表

运行方式：
    python -m examples.api.operator_api.pytorch_examples.main --script examples/api/operator_api/pytorch_examples/attention_model.py
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    def __init__(self, hidden_size=64, num_heads=4, dropout=0.0):
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError("hidden_size must be divisible by num_heads")

        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.v_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=False)

        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, query, key, value, mask=None):
        b, s_q, h = query.shape
        s_k = key.shape[1]

        q = self.q_proj(query)
        k = self.k_proj(key)
        v = self.v_proj(value)

        q = q.view(b, s_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(b, s_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(b, s_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale

        if mask is not None:
            scores = scores.masked_fill(mask == 0, float('-inf'))

        attn_weights = F.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)
        context = context.transpose(1, 2).contiguous().view(b, s_q, h)

        return self.out_proj(context)


class Model(nn.Module):
    """Self-attention wrapper — adaptor 要求的 Model 类。"""

    def __init__(self, hidden_size=64, num_heads=4, seq_len=32):
        super().__init__()
        self.attention = MultiHeadAttention(hidden_size, num_heads)
        self.attention.half()

    def forward(self, x):
        return self.attention(x, x, x)


def get_inputs():
    """adaptor 要求的 get_inputs 函数。"""
    torch.manual_seed(42)
    batch, seq, hidden = 2, 32, 64
    return [torch.randn(batch, seq, hidden, dtype=torch.float16)]


if __name__ == "__main__":
    model = Model()
    inputs = get_inputs()
    output = model(*inputs)
    print(f"Input:  {inputs[0].shape}")
    print(f"Output: {output.shape}")
    print("Model runs OK")
