from __future__ import annotations

import warnings

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from ops.eng.matmul_l0.a2a3 import EngMatmulL0


ARC_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)


def test_matmul_l0_uses_dsl_tilelang_style_aic_tiles():
    op_input = {
        "input_shapes": [[128, 64], [64, 128]],
        "output_shapes": [[128, 128]],
        "input_dtypes": [DType.FP16.name, DType.FP16.name],
        "output_dtypes": [DType.FP32.name],
        "target": BuiltinHardwareTarget(ARC_CONFIG.arch, aic_core_num=2),
        "extra_param": {
            "tuning_candidates": [{"tm": 64, "tn": 64, "tk1": 64, "tk0": 64}],
        },
    }

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = EngMatmulL0(EngMatmulL0.op_input_convert(op_input)).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.aic_cube_time > 0
    assert result.aic_mte1_time > 0
    assert result.aic_mte2_time > 0
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] == 4
    assert result.data_transfer["GM_2_L1"] == (128 * 64 + 64 * 128) * DType.FP16.size * 2
    assert result.data_transfer["L1_2_L0A"] == 128 * 64 * DType.FP16.size * 2
    assert result.data_transfer["L1_2_L0B"] == 64 * 128 * DType.FP16.size * 2
    assert result.data_transfer["L0C_2_GM"] == 128 * 128 * DType.FP32.size
    assert sorted(
        resource for resource in result.resource_busy_time if resource.startswith("cube")
    ) == ["cube:cv0", "cube:cv1"]
