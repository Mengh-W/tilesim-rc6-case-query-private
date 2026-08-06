# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from math import prod

import pytest

from core.common import BackendType, DType, OpType, op_registry
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorInput


ACCELERATOR = "core/config/arc_config/910B4-1/910B4-1.yaml"


def _build_case(weight_shape, scale_shape, offset_dtype, output_shape):
    init_registry()
    handler = op_registry.get_handler(OpType.QuantBatchMatmulV3, BackendType.THEO)
    op_input = OperatorInput(
        accelerator=ACCELERATOR,
        input_shapes=[
            [8193, 7168],
            weight_shape,
            scale_shape,
            scale_shape,
        ],
        output_shapes=[output_shape],
        input_dtypes=[DType.INT8, DType.INT8, DType.FP32, offset_dtype],
        output_dtypes=[DType.BF16],
        aic_core_num=20,
        aiv_core_num=40,
    )
    return handler(op_input)


def _assert_result_has_expected_transfers(result, n, weight_shape):
    accum_bytes = 8193 * n * DType.INT32.size
    output_bytes = 8193 * n * DType.BF16.size
    weight_bytes = prod(weight_shape) * DType.INT8.size

    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_fixpipe_time > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0
    assert result.data_transfer["L0C_2_L2"] == accum_bytes
    assert result.data_transfer["L2_2_UB"] == accum_bytes
    assert result.data_transfer["UB_2_L2"] == output_bytes + weight_bytes


def test_registry_uses_cube_quant_batch_matmul_model():
    init_registry()
    handler = op_registry.get_handler(OpType.QuantBatchMatmulV3, BackendType.THEO)

    assert handler.__module__ == "ops.theoretical_model.cube_op.quant_batch_matmul_v3"


@pytest.mark.parametrize(
    "weight_shape, scale_shape, offset_dtype, output_shape, n",
    [
        ([144, 448, 16, 32], [4608], DType.FP32, [8193, 4608], 4608),
        ([66, 448, 16, 32], [2112], DType.INT32, [8193, 2112], 2112),
    ],
)
def test_quant_batch_matmul_v3_cases_run(
    weight_shape, scale_shape, offset_dtype, output_shape, n
):
    result = _build_case(weight_shape, scale_shape, offset_dtype, output_shape).run()

    _assert_result_has_expected_transfers(result, n, weight_shape)
