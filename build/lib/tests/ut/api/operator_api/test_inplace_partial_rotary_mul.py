import pytest

from api.operator_api.op_latency_predict import op_latency_predict


ACCELERATOR = "core/config/arc_config/910B4/910B4.yaml"


def _request(**overrides):
    request = {
        "op_name": "InplacePartialRotaryMul",
        "input_shapes": [[2048, 1, 1, 512], [2048, 1, 1, 64], [2048, 1, 1, 64]],
        "output_shapes": [[2048, 1, 1, 512]],
        "input_precision": ["BF16", "FLOAT32", "FLOAT32"],
        "output_precision": ["BF16"],
        "backend_type": "theo",
        "core_num": 20,
        "accelerator": ACCELERATOR,
    }
    request.update(overrides)
    return request


def test_mixed_precision_case_counts_partial_slice_bytes():
    result = op_latency_predict(_request())

    assert "error" not in result
    # partial x BF16 + cos FP32 + sin FP32
    assert result["mem_volume"]["GM_2_UB"] == 1_310_720
    # only the BF16 partial slice is written back
    assert result["mem_volume"]["UB_2_L2"] == 262_144
    assert result["latency"] > 0


def test_input_dict_matches_shape_mode():
    shape_result = op_latency_predict(_request())
    dict_result = op_latency_predict(
        {
            "op_name": "InplacePartialRotaryMul",
            "input_dict": {
                "num_tokens": 2048,
                "num_heads": 1,
                "rotary_dim": 64,
                "input_dtype": "BF16",
                "rope_dtype": "FLOAT32",
            },
            "backend_type": "theo",
            "core_num": 20,
            "accelerator": ACCELERATOR,
        }
    )

    assert "error" not in dict_result
    assert dict_result["latency"] == pytest.approx(shape_result["latency"])
    assert dict_result["mem_volume"] == shape_result["mem_volume"]


def test_rope_table_is_reused_across_heads():
    result = op_latency_predict(
        _request(
            input_shapes=[[2048, 1, 16, 512], [2048, 1, 1, 64], [2048, 1, 1, 64]],
            output_shapes=[[2048, 1, 16, 512]],
        )
    )

    assert "error" not in result
    # x partial grows with heads; the broadcast cos/sin tables are read once.
    assert result["mem_volume"]["GM_2_UB"] == 5_242_880
    assert result["mem_volume"]["UB_2_L2"] == 4_194_304


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("input_shapes", [[2048, 1, 1, 512], [2048, 1, 1, 63], [2048, 1, 1, 63]], "positive even"),
        (
            "input_shapes",
            [[2048, 1, 1, 32], [2048, 1, 1, 64], [2048, 1, 1, 64]],
            "must not exceed",
        ),
        ("output_shapes", [[2048, 1, 1, 64]], "output shape"),
        ("input_precision", ["BF16", "FLOAT16", "FLOAT16"], "must match x dtype or use FP32"),
    ],
)
def test_invalid_inputs_are_rejected(field, value, message):
    overrides = {field: value}
    if field == "input_shapes" and value[0][-1] == 32:
        overrides["output_shapes"] = [value[0]]
    result = op_latency_predict(_request(**overrides))

    assert message in result["error"]
