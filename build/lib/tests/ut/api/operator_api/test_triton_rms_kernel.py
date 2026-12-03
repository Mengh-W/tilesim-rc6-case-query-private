import pytest

from api.operator_api.op_latency_predict import op_latency_predict


ACCELERATOR = "core/config/arc_config/910B4/910B4.yaml"


def _request(**overrides):
    request = {
        "op_name": "triton_rms_kernel",
        "input_shapes": [[8, 64, 192]],
        "output_shapes": [[8, 64, 192]],
        "input_precision": ["BF16"],
        "output_precision": ["BF16"],
        "backend_type": "theo",
        "core_num": 20,
        "accelerator": ACCELERATOR,
    }
    request.update(overrides)
    return request


def test_deepseek_q_rms_case():
    result = op_latency_predict(_request())

    assert "error" not in result
    tensor_bytes = 8 * 64 * 192 * 2
    assert result["mem_volume"]["GM_2_UB"] == tensor_bytes
    assert result["mem_volume"]["UB_2_L2"] == tensor_bytes
    assert result["component_latency"]["VEC"] > 0
    assert result["latency"] > 0


def test_flattened_kernel_shape():
    result = op_latency_predict(
        _request(
            input_shapes=[[16384, 512]],
            output_shapes=[[16384, 512]],
        )
    )

    assert "error" not in result
    assert result["mem_volume"]["GM_2_UB"] == 16384 * 512 * 2
    assert result["mem_volume"]["UB_2_L2"] == 16384 * 512 * 2


def test_input_dict_matches_shape_mode():
    shape_result = op_latency_predict(_request())
    dict_result = op_latency_predict(
        {
            "op_name": "TritonQRms",
            "input_dict": {
                "num_tokens": 8,
                "num_heads": 64,
                "dim": 192,
                "input_dtype": "BF16",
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
    ("overrides", "message"),
    [
        (
            {"input_shapes": [[8, 64, 2049]], "output_shapes": [[8, 64, 2049]]},
            "must not exceed",
        ),
        ({"input_shapes": [[8]]}, "shape"),
        ({"output_shapes": [[8, 64, 128]]}, "output shape"),
        (
            {"input_precision": ["INT8"], "output_precision": ["INT8"]},
            "only FP16",
        ),
    ],
)
def test_invalid_inputs_are_rejected(overrides, message):
    result = op_latency_predict(_request(**overrides))
    assert message in result["error"]
