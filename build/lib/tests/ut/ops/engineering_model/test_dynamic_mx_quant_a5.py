# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import CostModelSuite
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.dynamic_mx_quant.a5 import EngDynamicMxQuant, replay_dynamic_mx_quant_a5_tiling


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=64)


def _operator(shape, **attrs):
    return EngDynamicMxQuant(
        OperatorInput(
            target=TARGET,
            input_dict={"shape": shape, **attrs},
            param=OperatorExtraParam(),
        )
    )


def test_default_branch_selects_asc_micro_api_and_replays_source_tiling():
    op = _operator([2048, 4096])
    op._input_check()
    tiling = op.tiling

    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert (tiling.row_tile_num, tiling.col_tile_num, tiling.used_core_num) == (64, 1, 64)
    assert (tiling.row_normal_block_num, tiling.col_normal_block_num) == (32, 16)
    assert tiling.max_ub_block_num == 1480
    assert (tiling.ub_row_loop_num, tiling.ub_row_normal_block_num, tiling.ub_row_tail_block_num) == (3, 11, 10)
    assert tiling.tiling_key == 10


def test_rank3_shape_flattens_leading_axes_before_source_split():
    tiling = replay_dynamic_mx_quant_a5_tiling([2048, 8, 4096])
    assert (tiling.row_num, tiling.col_num) == (16384, 4096)
    assert tiling.row_normal_block_num == 256
    assert (tiling.ub_row_loop_num, tiling.ub_row_normal_block_num, tiling.ub_row_tail_block_num) == (24, 11, 3)


@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({"input_dtype": "FP16"}, "BF16 input"),
        ({"axis": 0}, "last quantization axis"),
        ({"round_mode": "floor"}, "round_mode=rint"),
        ({"dst_type": "FLOAT8_E4M3FN"}, "FLOAT4_E2M1"),
        ({"blocksize": 64}, "blocksize=32"),
        ({"scale_alg": 2}, "scale_alg=0"),
    ],
)
def test_unmodeled_public_branches_are_rejected(attrs, message):
    with pytest.raises(ValueError, match=message):
        _operator([2048, 4096], **attrs)._input_check()


def test_real_vfsimulator_smoke_has_no_costmodel_fallback():
    op = EngDynamicMxQuant(
        OperatorInput(
            target=BuiltinHardwareTarget(ArchName.N950PR_9599, aiv_core_num=1),
            input_dict={"shape": [1, 512]},
            param=OperatorExtraParam(),
        )
    )
    result = op.run()

    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert not result._diagnostics["costmodel"]["placeholders"]
    assert result.tuning_result["event_summary"]["op_counts"]["data_copy_pad"] == 3
    assert result.tuning_result["event_summary"]["op_counts"]["vf_begin"] == 3


def test_branch_summary_discloses_storage_vf_and_tail_boundaries():
    summary = _operator([2048, 8192]).branch_summary()
    assert "FP4x2" in summary["storage_proxy"]
    assert "Native BF16/uint16" in summary["vf_proxy"]
    assert summary["ub_rows"] == {"loops": 7, "normal": 5, "tail": 2}
    assert summary["ub_tail_upper_bound_pct"] == 0
    assert summary["modeled_rows_per_core"] == 32
    assert summary["unpriced_source_ops"] == []
