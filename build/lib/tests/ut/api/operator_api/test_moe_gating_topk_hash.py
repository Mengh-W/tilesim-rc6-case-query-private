import pytest

from api.operator_api.op_latency_predict import op_latency_predict


ACCELERATOR = "core/config/arc_config/910B4/910B4.yaml"


def _request(**overrides):
    request = {
        "op_name": "MoeGatingTopKHash",
        "input_shapes": [[32768, 256], [], [32768], [129280, 6]],
        "output_shapes": [[32768, 6], [32768, 6], [32768, 256]],
        "input_precision": ["FLOAT32", "UNDEFINED", "INT64", "INT32"],
        "output_precision": ["FLOAT32", "INT32", "FLOAT32"],
        "backend_type": "theo",
        "core_num": 20,
        "accelerator": ACCELERATOR,
    }
    request.update(overrides)
    return request


def test_deepseek_v4_hash_case_counts_accessed_bytes():
    result = op_latency_predict(_request())

    assert "error" not in result
    # x + input_ids + one k-entry tid2eid row per token.
    assert result["mem_volume"]["GM_2_UB"] == 34_603_008
    # out_flag=False: only y FP32 and expert_idx INT32 are written.
    assert result["mem_volume"]["UB_2_L2"] == 1_572_864
    assert result["latency"] > 0


def test_input_dict_matches_shape_mode():
    shape_result = op_latency_predict(_request())
    dict_result = op_latency_predict(
        {
            "op_name": "MoeGatingTopKHash",
            "input_dict": {
                "num_tokens": 32768,
                "num_experts": 256,
                "top_k": 6,
                "input_dtype": "FLOAT32",
                "input_ids_dtype": "INT64",
                "tid2eid_dtype": "INT32",
            },
            "backend_type": "theo",
            "core_num": 20,
            "accelerator": ACCELERATOR,
        }
    )

    assert "error" not in dict_result
    assert dict_result["latency"] == pytest.approx(shape_result["latency"])
    assert dict_result["mem_volume"] == shape_result["mem_volume"]


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("input_shapes", [[32768, 256], [256], [32768], [129280, 6]], "absent bias"),
        ("input_shapes", [[32768, 256], [], [32767], [129280, 6]], "input_ids"),
        ("input_precision", ["FLOAT16", "UNDEFINED", "INT64", "INT32"], "requires FP32"),
        ("output_shapes", [[32768, 8], [32768, 6], [32768, 256]], "y must"),
    ],
)
def test_invalid_inputs_are_rejected(field, value, message):
    result = op_latency_predict(_request(**{field: value}))
    assert message in result["error"]
