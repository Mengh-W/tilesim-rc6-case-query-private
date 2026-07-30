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


def test_provided_a8w8_case_runs():
    result = _build_case().run()
    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_fixpipe_time > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0


def test_group_list_values_are_required():
    with pytest.raises(ValueError, match="length E"):
        _build_case(group_list=[8244]).run()
