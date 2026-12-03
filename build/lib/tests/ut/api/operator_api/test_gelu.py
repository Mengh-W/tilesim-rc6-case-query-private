import pytest

from api.operator_api.op_latency_predict import op_latency_predict


ACCELERATOR = "core/config/arc_config/910B4/910B4.yaml"


def _request(shape, dtype="BF16", **overrides):
    request = {
        "op_name": "Gelu",
        "input_shapes": [shape],
        "output_shapes": [shape],
        "input_precision": [dtype],
        "output_precision": [dtype],
        "backend_type": "theo",
        "core_num": 40,
        "accelerator": ACCELERATOR,
    }
    request.update(overrides)
    return request


@pytest.mark.parametrize("shape", [[480, 576], [8, 128], [4096, 4096]])
def test_input_shapes_drive_prediction(shape):
    """修复前 shape 写死 128x128, 任何输入都得到同一预测; 现在 mem_volume
    必须随真实输入变化, 且 x 恰好读一次、写一次 (无游离 GM 张量)。"""
    result = op_latency_predict(_request(shape))

    assert "error" not in result
    tensor_bytes = shape[0] * shape[1] * 2
    assert result["mem_volume"]["GM_2_UB"] == tensor_bytes
    assert result["mem_volume"]["UB_2_L2"] == tensor_bytes
    assert result["latency"] > 0


def test_input_dtype_is_respected():
    """修复前 dtype 写死 FP32; shapes 模式下现在应跟随输入精度。"""
    bf16_result = op_latency_predict(_request([480, 576], "BF16"))
    fp32_result = op_latency_predict(_request([480, 576], "FLOAT32"))

    assert "error" not in bf16_result and "error" not in fp32_result
    assert fp32_result["mem_volume"]["GM_2_UB"] == 2 * bf16_result["mem_volume"]["GM_2_UB"]


def test_input_dict_mode():
    result = op_latency_predict({
        "op_name": "Gelu",
        "input_dict": {"row": 480, "col": 576},
        "backend_type": "theo",
        "core_num": 40,
        "accelerator": ACCELERATOR,
    })

    assert "error" not in result
    # input_dict 不携带精度信息, 按原实现的 FP32 计价
    assert result["mem_volume"]["GM_2_UB"] == 480 * 576 * 4
    assert result["latency"] > 0


def test_input_dict_missing_key():
    result = op_latency_predict({
        "op_name": "Gelu",
        "input_dict": {"row": 480},
        "backend_type": "theo",
        "core_num": 40,
        "accelerator": ACCELERATOR,
    })
    assert "col" in result["error"]


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"input_shapes": [[480, 576], [480, 576], [480, 576]]}, "<= 2"),
        ({"output_shapes": [[480, 128]]}, "input dim not match output"),
    ],
)
def test_invalid_inputs_are_rejected(overrides, message):
    result = op_latency_predict(_request([480, 576], **overrides))
    assert message in result["error"]
