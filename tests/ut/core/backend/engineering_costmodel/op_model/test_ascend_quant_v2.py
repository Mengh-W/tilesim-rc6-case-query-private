# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

import pytest

from api.operator_api.op_latency_predict_engineering import op_latency_predict
from core.backend.engineering_costmodel.op_model.ascend_quant_v2 import AscendQuantV2
from core.common.entity import DType, MemLoc, VecOpType
from core.config.arc_spec import load_arc_config


ACCELERATOR = "core/config/arc_config/910B4-1/910B4-1.yaml"


def _model(**kwargs):
    return AscendQuantV2(DType.BF16, DType.INT8, **kwargs)


def test_bf16_per_channel_body_matches_a2_a3_kernel():
    assert [op.op_type for op in _model()._body_ops_with_offset] == [
        VecOpType.CONV_BF162F32,
        VecOpType.VMUL,
        VecOpType.VADD,
        VecOpType.CONV_F322S32R,
        VecOpType.CONV_DEQ,
        VecOpType.CONV_F162S8R,
    ]


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ([[32, 1536], [1536], [1536]], (32, 0, 1, 1, 1536)),
        ([[64, 1536], [1536], [1536]], (32, 0, 2, 2, 1536)),
        ([[128, 2048], [2048], [2048]], (32, 0, 4, 4, 2048)),
        ([[128, 7168], [7168], [7168]], (32, 0, 4, 1, 7168)),
        ([[8, 7168], [7168], [7168]], (40, 11, 1536, 1, 1536)),
    ],
)
def test_tiling_replays_cann_910b_host_rules(shape, expected):
    model = _model()
    arc_config = load_arc_config(ACCELERATOR)
    dim0, dim1, has_offset, is_per_tensor = model._shape(shape)
    tiling = model._tiling(
        dim0,
        dim1,
        has_offset,
        is_per_tensor,
        arc_config.local_mem[MemLoc.UB],
        40,
    )

    assert (
        tiling.used_cores,
        tiling.block_axis,
        tiling.block_factor,
        tiling.base_n,
        tiling.base_len,
    ) == expected


def test_offset_and_sqrt_mode_change_source_command_sequence():
    model = _model(sqrt_mode=True)
    assert VecOpType.VADD in [op.op_type for op in model._body_ops_with_offset]
    assert VecOpType.VADD not in [op.op_type for op in model._body_ops_without_offset]
    assert [op.op_type for op in model._body_ops_with_offset].count(VecOpType.VMUL) == 2


@pytest.mark.parametrize(
    ("input_dtype", "first_op"),
    [
        (DType.FP16, VecOpType.CONV_F162F32),
        (DType.FP32, VecOpType.VMUL),
    ],
)
def test_fp16_fp32_a2_a3_kernel_sequences_remain_supported(input_dtype, first_op):
    model = AscendQuantV2(input_dtype, DType.INT8)
    assert model._body_ops_with_offset[0].op_type == first_op


def test_per_head_branch_is_reported_as_unsupported():
    with pytest.raises(ValueError, match="per-head"):
        _model(axis=-2)._shape([[2, 4, 8], [4], [4]])


def test_classic_api_accepts_gap_metadata_without_shape_fitting():
    result = op_latency_predict(
        {
            "op_name": "AscendQuantV2",
            "input_shapes": [[32, 7168], [7168], [7168]],
            "output_shapes": [[32, 7168]],
            "input_precision": ["BF16", "BF16", "BF16"],
            "output_precision": ["INT8"],
            "accelerator": ACCELERATOR,
            "core_num": 40,
            "extra_param": {
                "enable_fit": False,
                "row": 32,
                "col": 7168,
                "total_elements": 229376,
            },
        }
    )

    assert "error" not in result
    assert result["latency"] > 0
    assert result["tiling_info"]["name_0"]["ub_m"] == 1
    assert result["tiling_info"]["name_0"]["ub_n"] == 7168
