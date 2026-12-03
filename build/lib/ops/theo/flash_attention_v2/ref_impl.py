"""Dense BNSD FlashAttentionScore reference for theoretical tracing.

This is deliberately limited to the documented dense, no-PSE/no-dropout,
non-GQA subset.  Its graph expresses the CANN interface formula directly:
QK^T, scale, softmax, and PV.  QKV/out projection and a non-contractual
software block schedule are intentionally absent.
"""

from __future__ import annotations

import torch
import torch.nn as nn


_UNLIMITED_TOKENS = 2_147_483_647


class Model(nn.Module):
    """CANN FlashAttentionScore dense BNSD reference, without auxiliary outputs."""

    def forward(self, query, key, value):
        # BNSD: [batch, heads, sequence, head_dim].  The wrapper establishes
        # qD == kD >= vD and equal batch/head dimensions before tracing.
        scores = torch.matmul(query, key.transpose(-2, -1))
        # CANN's scaleValue default is 1.0.  Its numerical value does not
        # change this theoretical model's operation count, so it is fixed
        # rather than exposed as a request parameter.
        scaled_scores = scores * 1.0
        probability = torch.softmax(scaled_scores, dim=-1)
        return torch.matmul(probability, value)


def make_meta_inputs(query_shape, key_shape, value_shape, dtype):
    """Build trace-only CANN Q/K/V inputs without data allocation or torch_npu."""
    tensors = [
        torch.empty(tuple(shape), dtype=dtype, device="meta")
        for shape in (query_shape, key_shape, value_shape)
    ]
    return tensors
