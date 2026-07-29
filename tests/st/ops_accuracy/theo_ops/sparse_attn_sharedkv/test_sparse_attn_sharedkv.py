# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
from api.operator_api.op_latency_predict import op_latency_predict
from tests.st.ops_accuracy.theo_ops.theo_ops_test_util import theo_operator_check
from tests.st.profiling_convert_util import ProfilingDataFormat


ACCELERATOR_910B4_1 = "core/config/arc_config/910B4-1/910B4-1.yaml"


def test_sparse_attn_sharedkv_dsv4_vllm_910B4_1_returns_latency():
    theo_operator_check(
        "910B4-1",
        "sparse_attn_sharedkv_dsv4_vllm.csv",
        accuracy_required=0.0068,
        profiling_format=ProfilingDataFormat.ZHANLU,
    )


def test_sparse_attn_sharedkv_input_dict_returns_latency():
    result = op_latency_predict({
        "op_name": "SparseAttnSharedkv",
        "backend_type": "theo",
        "accelerator": ACCELERATOR_910B4_1,
        "core_num": 20,
        "input_dict": {
            "q_rows": 128,
            "kv_tokens": 128,
            "d": 512,
            "input_dtype": "BFLOAT16",
            "output_dtype": "BFLOAT16",
        },
    })
    assert "error" not in result
    assert result["latency"] > 0
