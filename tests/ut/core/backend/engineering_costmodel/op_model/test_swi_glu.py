# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

import pytest

from api.operator_api.op_latency_predict_engineering import op_latency_predict
from core.backend.engineering_costmodel.op_model.swi_glu import SwiGluModel
from core.common.entity import DType, MemLoc, VecOpType
from core.config.arc_spec import load_arc_config


ACCELERATOR = "core/config/arc_config/910B4-1/910B4-1.yaml"


def _model(dim=-1):
    return SwiGluModel(DType.BF16, DType.BF16, dim=dim)


def test_swi_glu_bf16_body_matches_a2_a3_kernel():
    assert [op.op_type for op in _model()._vector_ops] == [
        VecOpType.CONV_BF162F32,
        VecOpType.VMULS,
        VecOpType.VEXP,
        VecOpType.VADDS,
        VecOpType.VDIV,
        VecOpType.CONV_BF162F32,
        VecOpType.VMUL,
        VecOpType.CONV_F322BF16,
    ]


@pytest.mark.parametrize(
    ("shape", "expected"),
    [
        ([16, 512], (16, 256, 1, True)),
        ([16, 4608], (5, 1792, 8, True)),
        ([512, 4096], (19, 512, 40, True)),
        ([524288, 4096], (19, 512, 40, True)),
    ],
)
def test_swi_glu_tiling_replays_cann_host_rules(shape, expected):
    model = _model()
    arc_config = load_arc_config(ACCELERATOR)
    row, col = model._shape([shape])
    tiling = model._tiling(row, col, arc_config.local_mem[MemLoc.UB], 40)

    assert (
        tiling.base_row,
        tiling.base_col,
        tiling.used_cores,
        tiling.double_buffer,
    ) == expected


def test_swi_glu_dim_controls_row_and_column_flattening():
    assert _model(dim=1)._shape([[2, 4, 8]]) == (2, 16)


def test_swi_glu_rejects_odd_split_suffix():
    with pytest.raises(ValueError, match="even size"):
        _model()._shape([[2, 7]])


def test_swi_glu_classic_api_registration():
    result = op_latency_predict(
        {
            "op_name": "SwiGlu",
            "input_shapes": [[16, 4608]],
            "output_shapes": [[16, 2304]],
            "input_precision": ["BF16"],
            "output_precision": ["BF16"],
            "accelerator": ACCELERATOR,
            "core_num": 40,
            "extra_param": {},
        }
    )

    assert "error" not in result
    assert result["latency"] > 0
    assert result["tiling_info"]["name_0"]["ub_m"] == 5
    assert result["tiling_info"]["name_0"]["ub_n"] == 1792
