# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import pytest

from core.common import BackendType, DType, OpType, op_registry
from core.common.op_registry import init_registry
from core.pipeline.basic_operator import OperatorInput
from ops.theoretical_model.cube_op.transpose_batch_matmul import (
    TransposeBatchMatMulExtraParam,
)


def _build_case(canonical_four_slot=False):
    init_registry()
    handler = op_registry.get_handler(OpType.TransposeBatchMatMul, BackendType.THEO)
    input_shapes = [[16, 128, 512], [16, 512, 128]]
    input_dtypes = [DType.BF16, DType.BF16]
    if canonical_four_slot:
        input_shapes += [[], []]
        input_dtypes += [DType.UNDEFINED, DType.UNDEFINED]

    op_input = OperatorInput(
        accelerator="core/config/arc_config/910B4-1/910B4-1.yaml",
        input_shapes=input_shapes,
        output_shapes=[[128, 16, 128]],
        input_dtypes=input_dtypes,
        output_dtypes=[DType.BF16],
        aic_core_num=20,
        aiv_core_num=40,
        param=TransposeBatchMatMulExtraParam(),
    )
    return handler(op_input)


def _build_input_dict_case():
    init_registry()
    handler = op_registry.get_handler(OpType.TransposeBatchMatMul, BackendType.THEO)
    op_input = OperatorInput(
        accelerator="core/config/arc_config/910B4-1/910B4-1.yaml",
        input_dict={
            "batch": 16,
            "m": 128,
            "k": 512,
            "n": 128,
            "input_dtype": "BF16",
        },
        aic_core_num=20,
        aiv_core_num=40,
        param=TransposeBatchMatMulExtraParam(),
    )
    return handler(op_input)


@pytest.mark.parametrize("canonical_four_slot", [False, True])
def test_provided_case_runs(canonical_four_slot):
    operator = _build_case(canonical_four_slot)
    result = operator.run()

    input_bytes = (
        16 * 128 * 512 * DType.BF16.size
        + 16 * 512 * 128 * DType.BF16.size
    )
    output_bytes = 128 * 16 * 128 * DType.BF16.size

    assert operator._dynamic_shape_assign() == {
        "TBMM_BM": 16 * 128,
        "TBMM_K": 512,
        "TBMM_N": 128,
        "TBMM_DTYPE": DType.BF16,
    }
    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_mte2_time > 0
    assert result.aic_fixpipe_time > 0
    assert result.aiv_time == 0
    assert result.aiv_vec_time == 0
    assert result.aiv_mte2_time == 0
    assert result.aiv_mte3_time == 0
    assert result.data_transfer["GM_2_L2"] == input_bytes
    assert result.data_transfer["L2_2_L1"] == input_bytes
    assert result.data_transfer["L0C_2_L2"] == output_bytes


def test_master_input_dict_matches_shape_path():
    shape_result = _build_case().run()
    input_dict_operator = _build_input_dict_case()
    input_dict_result = input_dict_operator.run()

    assert input_dict_operator._logical_dimensions() == (16, 128, 512, 128)
    assert input_dict_result.latency == shape_result.latency
    assert input_dict_result.aic_cube_time == shape_result.aic_cube_time
    assert input_dict_result.aic_mte2_time == shape_result.aic_mte2_time
    assert input_dict_result.aic_fixpipe_time == shape_result.aic_fixpipe_time
    assert input_dict_result.data_transfer == shape_result.data_transfer


def test_rejects_wrong_permuted_output_shape():
    operator = _build_case()
    operator.op_input.output_shapes = [[16, 128, 128]]
    with pytest.raises(ValueError, match="output after perm_y"):
        operator.run()


def test_rejects_nonempty_bias_or_scale():
    operator = _build_case(canonical_four_slot=True)
    operator.op_input.input_shapes[2] = [128]
    operator.op_input.input_dtypes[2] = DType.BF16
    with pytest.raises(ValueError, match="does not support bias or scale"):
        operator.run()
