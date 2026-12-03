# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import CostModelSuite
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.quant_batch_matmul_v3.a5 import EngQuantBatchMatmulV3, replay_a5_mx_basic_tiling


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64)


def _case(m=2048, n=8192, k=1024):
    return {
        "shapes": [
            [m, k],
            [n, k],
            [n, k // 64, 2],
            [m, k // 64, 2],
        ]
    }


def _operator(data=None):
    return EngQuantBatchMatmulV3(
        OperatorInput(
            target=TARGET,
            input_dict=data or _case(),
            param=OperatorExtraParam(),
        )
    )


def test_model_selects_asc_micro_api_and_replays_source_default_tiling():
    op = _operator()
    op._input_check()
    tiling = op.tiling

    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert (tiling.base_m, tiling.base_n, tiling.base_k) == (256, 256, 256)
    assert (tiling.step_k, tiling.k_l1, tiling.scale_k_l1) == (2, 512, 1024)
    assert (tiling.m_tiles, tiling.n_tiles, tiling.used_core_num) == (8, 32, 32)


def test_underutilized_n512_case_uses_source_core_split():
    tiling = replay_a5_mx_basic_tiling(2048, 512, 4096, 32)
    assert (tiling.base_m, tiling.base_n, tiling.base_k) == (128, 256, 256)
    assert tiling.m_tiles * tiling.n_tiles == 32


@pytest.mark.parametrize(
    ("update", "message"),
    [
        ({"transpose_x2": False}, "transpose_x2=true"),
        ({"x1_dtype": "INT8"}, "FLOAT4_E2M1"),
        ({"has_bias": True}, "outside the modeled"),
        ({"shapes": [[2048, 1024], [8192, 1024], [8192, 15, 2], [2048, 16, 2]]}, "scale shape"),
    ],
)
def test_unsupported_or_malformed_branches_are_rejected(update, message):
    data = _case()
    data.update(update)
    with pytest.raises(ValueError, match=message):
        _operator(data)._input_check()


def test_small_end_to_end_run_has_no_costmodel_fallbacks_or_placeholders():
    result = _operator(_case(512, 512, 512)).run()
    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert result._diagnostics["costmodel"]["placeholders"] == []
    assert result.tuning_result["event_summary"]["op_counts"]["load_data"] > 0
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] > 0


def test_branch_summary_discloses_storage_proxy_and_runtime_gate():
    summary = _operator().branch_summary()
    assert summary["kernel"] == "QbmmMxBasicApiKernel"
    assert "FP4x2" in summary["storage_proxy"]
    assert "BLAZE" in summary["runtime_gate"]
