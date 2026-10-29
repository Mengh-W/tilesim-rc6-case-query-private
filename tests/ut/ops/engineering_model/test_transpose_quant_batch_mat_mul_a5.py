# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import CostModelSuite
from core.common.entity import DType
from core.pipeline.basic_operator import OperatorInput
from ops.eng.transpose_quant_batch_mat_mul.a5 import (
    EngTransposeQuantBatchMatMul,
    TransposeQuantBatchMatMulExtraParam,
    replay_tqbmm_mxfp8_tiling,
)


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64)


def _shapes(m=2048, batch=8, k=4096, n=1024):
    return [
        [m, batch, k],
        [batch, k, n],
        [m, batch, k // 64, 2],
        [batch, k // 64, n, 2],
    ]


def _operator(data=None):
    return EngTransposeQuantBatchMatMul(
        OperatorInput(
            target=TARGET,
            input_dict=data or {"shapes": _shapes()},
            param=TransposeQuantBatchMatMulExtraParam(),
        )
    )


def test_supplied_case_selects_micro_api_and_replays_arch35_tiling():
    op = _operator()
    op._input_check()
    tiling = op.tiling

    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert (tiling.base_m, tiling.base_n, tiling.base_k) == (256, 256, 128)
    assert (tiling.depth_a1, tiling.depth_b1, tiling.step_k, tiling.k_l1) == (4, 4, 2, 256)
    assert (tiling.m_tiles, tiling.n_tiles, tiling.used_core_num) == (8, 4, 32)
    assert (tiling.scale_factor_a, tiling.scale_factor_b) == (16, 16)


def test_formal_input_path_preserves_public_shape_contract():
    shapes = _shapes(512, 2, 512, 256)
    op = EngTransposeQuantBatchMatMul(
        OperatorInput(
            target=TARGET,
            input_shapes=shapes,
            output_shapes=[[512, 2, 256]],
            input_dtypes=[DType.FP8, DType.FP8, DType.FP8, DType.FP8],
            output_dtypes=[DType.BF16],
            param=TransposeQuantBatchMatMulExtraParam(),
        )
    )
    op._input_check()
    assert op.branch_summary()["logical_shape"] == {"batch": 2, "m": 512, "n": 256, "k": 512}


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"perm_x2": [0, 2, 1]}, "requires perm_x1"),
        ({"group_size": 64}, "group_size must be 32"),
        ({"x1_dtype": "FLOAT8_E5M2"}, "FLOAT8_E4M3FN"),
        ({"batch_split_factor": 2}, "batch_split_factor=1"),
        ({"shapes": [[512, 2, 512], [2, 512, 256], [512, 2, 7, 2], [2, 8, 256, 2]]}, "x1_scale shape"),
    ],
)
def test_unsupported_or_malformed_branches_are_rejected(update, message):
    data = {"shapes": _shapes(512, 2, 512, 256)}
    data.update(update)
    with pytest.raises(ValueError, match=message):
        _operator(data)._input_check()


def test_small_end_to_end_run_has_no_fallbacks_or_placeholders():
    result = _operator({"shapes": _shapes(512, 2, 512, 256)}).run()
    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert result._diagnostics["costmodel"]["placeholders"] == []
    assert result.tuning_result["event_summary"]["op_counts"]["load_data"] > 0
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] > 0


def test_tiling_rejects_non_mx_k():
    with pytest.raises(ValueError, match="divisible by 64"):
        replay_tqbmm_mxfp8_tiling(2, 512, 256, 500, 32)
