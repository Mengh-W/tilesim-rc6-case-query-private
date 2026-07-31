# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import pytest

from core.common import BackendType, DType, OpType, op_registry
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorInput
from ops.theoretical_model.cv_fused_op.grouped_matmul_swiglu_quant import (
    GroupedMatmulSwigluQuantExtraParam,
)


def _build_case(group_list=None):
    init_registry()
    group_list = [4106, 8244] if group_list is None else group_list
    handler = op_registry.get_handler(OpType.GroupedMatmulSwigluQuant, BackendType.THEO)
    op_input = OperatorInput(
        accelerator="core/config/arc_config/910B4-1/910B4-1.yaml",
        input_shapes=[
            [1048704, 7168],
            [2, 128, 448, 16, 32],
            [2, 4096],
            [1048704],
            [2],
        ],
        output_shapes=[[1048704, 2048], [1048704]],
        input_dtypes=[DType.INT8, DType.INT8, DType.FP32, DType.FP32, DType.INT64],
        output_dtypes=[DType.INT8, DType.FP32],
        aic_core_num=20,
        aiv_core_num=40,
        param=GroupedMatmulSwigluQuantExtraParam(
            group_list=group_list,
            group_list_type=0,
        ),
    )
    return handler(op_input)


def _build_input_dict_case(group_list=None):
    init_registry()
    group_list = [4106, 8244] if group_list is None else group_list
    handler = op_registry.get_handler(OpType.GroupedMatmulSwigluQuant, BackendType.THEO)
    op_input = OperatorInput(
        accelerator="core/config/arc_config/910B4-1/910B4-1.yaml",
        input_dict={
            "m": 1048704,
            "k": 7168,
            "n_dynamic": 4096,
            "experts": 2,
            "n1": 128,
            "k1": 448,
            "n0": 32,
            "k0": 16,
            "input_dtype": "INT8",
            "weight_scale_dtype": "FP32",
            "x_scale_dtype": "FP32",
            "group_dtype": "INT64",
            "group_list": group_list,
            "group_list_type": 0,
        },
        aic_core_num=20,
        aiv_core_num=40,
        param=GroupedMatmulSwigluQuantExtraParam(),
    )
    return handler(op_input)


def test_provided_a8w8_case_runs():
    result = _build_case().run()
    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_fixpipe_time > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_master_input_dict_preserves_group_list_values():
    shape_result = _build_case().run()
    input_dict_operator = _build_input_dict_case()
    input_dict_result = input_dict_operator.run()

    assert input_dict_operator._group_sizes() == [4106, 4138]
    assert input_dict_result.latency == shape_result.latency
    assert input_dict_result.aic_cube_time == shape_result.aic_cube_time
    assert input_dict_result.aic_mte2_time == shape_result.aic_mte2_time
    assert input_dict_result.aic_fixpipe_time == shape_result.aic_fixpipe_time
    assert input_dict_result.aiv_vec_time == shape_result.aiv_vec_time
    assert input_dict_result.data_transfer == shape_result.data_transfer


def test_group_list_values_are_required():
    with pytest.raises(ValueError, match="length E"):
        _build_case(group_list=[8244]).run()

    operator = _build_input_dict_case()
    del operator.op_input.input_dict["group_list"]
    with pytest.raises(ValueError, match="group_list"):
        operator.run()
