"""Registered PyTorch-theoretical FlashAttentionV2 service example.

Run from the repository root (with PyTorch installed):
    python -m examples.api.operator_api.pytorch_theo_examples.flash_attention_v2_demo
"""

from __future__ import annotations

import json

from api.operator_api.op_latency_predict import op_latency_predict


def request() -> dict:
    """Build an old-envelope request; field semantics are documented by the model README."""
    return {
        "op_name": "FlashAttentionV2",
        "backend_type": "theo",
        "target": {"type": "builtin", "arch": "910B3"},
        # CANN BNSD layout: Q, K, V are each [batch, heads, sequence, head_dim].
        "input_shapes": [[1, 4, 64, 16], [1, 4, 64, 16], [1, 4, 64, 16]],
        "output_shapes": [[1, 4, 64, 16]],
        "input_precision": ["FLOAT16", "FLOAT16", "FLOAT16"],
        "output_precision": ["FLOAT16"],
    }


def main() -> None:
    print(json.dumps(op_latency_predict(request()), indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
