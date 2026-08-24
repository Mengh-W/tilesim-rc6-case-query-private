# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

import pytest

from api.operator_api.op_latency_predict import op_latency_predict


def _assert_regression_result(result):
    assert "error" not in result
    assert result["kernel_body_latency"] == pytest.approx(2611.151008170573)
    assert result["kernel_launch_overhead"] == pytest.approx(2.6)
    assert result["latency"] == pytest.approx(
        result["kernel_body_latency"] + result["kernel_launch_overhead"]
    )
    assert result["component_latency"]["MTE2"] == pytest.approx(2611.151008170573)
    assert result["component_latency"]["CUBE"] == pytest.approx(540.1755151515151)
    assert result["mem_volume"]["GM_2_L1"] == 9_126_805_504


def test_sparse_flash_attention_nine_inputs_use_per_token_sparse_loads():
    request = {
        "op_name": "SparseFlashAttention",
        "backend_type": "theo",
        "accelerator": "core/config/arc_config/910B4-1/910B4-1.yaml",
        "core_num": 20,
        "input_shapes": [
            [2048, 16, 512],
            [1453, 128, 1, 512],
            [1453, 128, 1, 512],
            [2048, 1, 2048],
            [1, 32],
            [1],
            [1],
            [2048, 16, 64],
            [1453, 128, 1, 64],
        ],
        "input_precision": [
            "BFLOAT16",
            "BFLOAT16",
            "BFLOAT16",
            "INT32",
            "INT32",
            "INT32",
            "INT32",
            "BFLOAT16",
            "BFLOAT16",
        ],
        "output_shapes": [[2048, 16, 512]],
        "output_precision": ["BFLOAT16"],
    }

    result = op_latency_predict(request)

    _assert_regression_result(result)


def test_sparse_flash_attention_master_input_dict_keeps_sparse_load_model():
    request = {
        "op_name": "SparseFlashAttention",
        "backend_type": "theo",
        "accelerator": "core/config/arc_config/910B4-1/910B4-1.yaml",
        "core_num": 20,
        "input_dict": {
            "seq_len": 2048,
            "heads": 16,
            "heads_kv": 1,
            "dim": 512,
            "tail_dim": 64,
            "top_k": 2048,
            "batch": 1,
            "seq_len_kv": 1453,
            "input_dtype": "BFLOAT16",
        },
    }

    result = op_latency_predict(request)

    _assert_regression_result(result)
