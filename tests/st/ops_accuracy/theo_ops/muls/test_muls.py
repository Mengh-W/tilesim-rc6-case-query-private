# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from api.operator_api.op_latency_predict import op_latency_predict


ACCELERATOR_910B4 = "core/config/arc_config/910B4/910B4.yaml"


def _request(input_dict=None, **shape_fields):
    request = {
        "op_name": "Muls",
        "backend_type": "theo",
        "accelerator": ACCELERATOR_910B4,
        "core_num": 40,
        **shape_fields,
    }
    if input_dict is not None:
        request["input_dict"] = input_dict
    return request


def test_muls_input_dict_returns_latency():
    result = op_latency_predict(_request({
        "total_elements": 2048 * 7168,
        "input_dtype": "BF16",
    }))

    assert "error" not in result
    assert result["latency"] > 0
    assert result["component_latency"]["VEC"] > 0


def test_muls_input_dict_requires_all_fields():
    result = op_latency_predict(_request({"total_elements": 2048 * 7168}))

    assert "missing required input_dict key 'input_dtype'" in result["error"]


def test_muls_shape_fallback_matches_input_dict():
    input_dict_result = op_latency_predict(_request({
        "total_elements": 2048 * 7168,
        "input_dtype": "BF16",
    }))
    shape_result = op_latency_predict(_request(
        input_shapes=[[2048, 7168]],
        output_shapes=[[2048, 7168]],
        input_precision=["BF16"],
        output_precision=["BF16"],
    ))

    assert "error" not in shape_result
    assert shape_result["latency"] == input_dict_result["latency"]
    assert shape_result["component_latency"] == input_dict_result["component_latency"]
