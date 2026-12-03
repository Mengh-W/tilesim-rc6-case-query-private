# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from api.operator_api.op_latency_predict import op_latency_predict


def test_bnsd_nbsd_uses_nbsd_output_layout():
    input_shapes = [
        [2, 4, 1, 64],
        [4, 1, 128, 64],
        [4, 1, 128, 64],
    ] + [[] for _ in range(11)] + [[2, 2]]
    input_precision = ["BF16"] * len(input_shapes)
    input_precision[14] = "INT32"
    request = {
        "op_name": "FusedInferAttentionScore",
        "backend_type": "theo",
        "accelerator": "core/config/arc_config/910B4-1/910B4-1.yaml",
        "core_num": 20,
        "input_shapes": input_shapes,
        "input_precision": input_precision,
        "output_shapes": [[4, 2, 1, 64]],
        "output_precision": ["BF16"],
        "extra_param": {
            "input_layout": "BNSD_NBSD",
            "actual_seq_lengths_kv": [128, 128],
            "has_block_table": True,
            "num_heads": 4,
            "num_key_value_heads": 1,
            "block_size": 128,
        },
    }

    result = op_latency_predict(request)

    assert "error" not in result
