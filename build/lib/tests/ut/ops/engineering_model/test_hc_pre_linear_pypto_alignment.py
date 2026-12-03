from __future__ import annotations

import warnings

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.hc_pre_linear.a2a3 import EngHcPreLinear


ARC_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)


def test_hc_pre_linear_single_block_matches_pypto_alignment_counts():
    op_input = OperatorInput(
        target=BuiltinHardwareTarget(
            ARC_CONFIG.arch, aic_core_num=24, aiv_core_num=48
        ),
        input_shapes=[[16, 16384], [24, 16384]],
        output_shapes=[[16, 32]],
        input_dtypes=[DType.FP32, DType.FP32],
        output_dtypes=[DType.FP32],
        param=OperatorExtraParam(),
        input_dict={"task_id": 1},
    )

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = EngHcPreLinear(op_input).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"] == {
        "copy": 17,
        "mmad": 4,
    }
    assert result.data_transfer["GM_2_L1"] == 163840
    assert result.data_transfer["L1_2_L0A"] == 65536
    assert result.data_transfer["L1_2_L0B"] == 131072
    assert result.data_transfer["L0C_2_GM"] == 2048
