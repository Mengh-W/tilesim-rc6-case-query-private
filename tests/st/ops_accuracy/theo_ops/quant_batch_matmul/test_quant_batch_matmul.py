# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import pytest

from core.common import BackendType, DType, OpType, op_registry
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorInput
from ops.theoretical_model.cv_fused_op.quant_batch_matmul import (
    QuantBatchMatmulV3ExtraParam,
)


def _build_kc_case(canonical_six_slot=False):
    init_registry()
    handler = op_registry.get_handler(OpType.QuantBatchMatmulV3, BackendType.THEO)
    input_shapes = [
        [8193, 7168],
        [144, 448, 16, 32],
        [4608],
        [8193],
    ]
    input_dtypes = [DType.INT8, DType.INT8, DType.FP32, DType.FP32]
    if canonical_six_slot:
        input_shapes = input_shapes[:3] + [[], [], input_shapes[3]]
        input_dtypes = input_dtypes[:3] + [
            DType.UNDEFINED,
            DType.UNDEFINED,
            input_dtypes[3],
        ]

    op_input = OperatorInput(
        accelerator="core/config/arc_config/910B4-1/910B4-1.yaml",
        input_shapes=input_shapes,
        output_shapes=[[8193, 4608]],
        input_dtypes=input_dtypes,
        output_dtypes=[DType.BF16],
        aic_core_num=20,
        aiv_core_num=40,
        param=QuantBatchMatmulV3ExtraParam(),
    )
    return handler(op_input)


def _build_tc_bias_case(canonical_six_slot=False):
    init_registry()
    handler = op_registry.get_handler(OpType.QuantBatchMatmulV3, BackendType.THEO)
    input_shapes = [
        [8193, 7168],
        [66, 448, 16, 32],
        [2112],
        [2112],
    ]
    input_dtypes = [DType.INT8, DType.INT8, DType.FP32, DType.INT32]
    if canonical_six_slot:
        input_shapes = input_shapes[:3] + [[], input_shapes[3], []]
        input_dtypes = input_dtypes[:3] + [
            DType.UNDEFINED,
            input_dtypes[3],
            DType.UNDEFINED,
        ]

    op_input = OperatorInput(
        accelerator="core/config/arc_config/910B4-1/910B4-1.yaml",
        input_shapes=input_shapes,
        output_shapes=[[8193, 2112]],
        input_dtypes=input_dtypes,
        output_dtypes=[DType.BF16],
        aic_core_num=20,
        aiv_core_num=40,
        param=QuantBatchMatmulV3ExtraParam(),
    )
    return handler(op_input)


@pytest.mark.parametrize("canonical_six_slot", [False, True])
def test_provided_kc_case_runs(canonical_six_slot):
    result = _build_kc_case(canonical_six_slot).run()
    accum_bytes = 8193 * 4608 * DType.INT32.size
    output_bytes = 8193 * 4608 * DType.BF16.size

    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_fixpipe_time > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0
    assert result.data_transfer["L0C_2_L2"] == accum_bytes
    assert result.data_transfer["L2_2_UB"] == accum_bytes
    assert result.data_transfer["UB_2_L2"] == output_bytes


@pytest.mark.parametrize("canonical_six_slot", [False, True])
def test_provided_tc_bias_case_runs(canonical_six_slot):
    result = _build_tc_bias_case(canonical_six_slot).run()
    accum_bytes = 8193 * 2112 * DType.INT32.size
    output_bytes = 8193 * 2112 * DType.BF16.size

    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_fixpipe_time > 0
    assert result.aiv_vec_time > 0
    assert result.aiv_mte2_time > 0
    assert result.aiv_mte3_time > 0
    assert result.data_transfer["L0C_2_L2"] == accum_bytes
    assert result.data_transfer["L2_2_UB"] == accum_bytes
    assert result.data_transfer["UB_2_L2"] == output_bytes


def test_compact_four_rejects_unknown_role():
    operator = _build_kc_case()
    operator.op_input.input_dtypes[3] = DType.BF16
    with pytest.raises(ValueError, match="compact input 4"):
        operator.run()
