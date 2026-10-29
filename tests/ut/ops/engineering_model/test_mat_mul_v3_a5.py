from __future__ import annotations

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.backend_config import CostModelSuite
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.matmul_l0 import EngMatmulL0
from ops.eng.matmul_l0.a5 import replay_mat_mul_v3_a5_tiling


TARGET = BuiltinHardwareTarget(ArchName.N950PR_9599, aic_core_num=32, aiv_core_num=64)


def _operator(x1=(513, 128), x2=(128, 128), **attrs):
    data = {"shapes": [list(x1), list(x2)], **attrs}
    return EngMatmulL0(OperatorInput(target=TARGET, input_dict=data, param=OperatorExtraParam()))


def test_a5_matmul_v3_selects_asc_micro_api_and_source_tn_contract():
    op = _operator()
    op._input_check()
    assert op.costmodel_selection.suite is CostModelSuite.ASCEND_C_API
    assert op.branch_summary()["branch_id"] == "bf16_nd_nd_tn_no_bias"
    assert op.branch_summary()["logical_shape"] == {"m": 513, "n": 128, "k": 128}


def test_supplied_stream_k_shape_replays_priority_before_basic_aswt():
    tiling = replay_mat_mul_v3_a5_tiling(2048, 4, 16384, 32)
    assert tiling.strategy == "BASIC_STREAM_K"
    assert tiling.kernel_model == "STREAM_K"
    assert tiling.split_k == 4
    assert tiling.used_core_num == 32


def test_supplied_skinny_shapes_replay_a_and_b_full_load():
    assert replay_mat_mul_v3_a5_tiling(1, 129280, 4096, 32).full_load == "A_FULL_LOAD"
    assert replay_mat_mul_v3_a5_tiling(131072, 128, 128, 32).full_load == "B_FULL_LOAD"


@pytest.mark.parametrize(
    ("attrs", "message"),
    [
        ({"transpose_x2": False}, "transpose_x2=true"),
        ({"input_dtype": "FP16"}, "BF16"),
        ({"has_bias": True}, "bias"),
        ({"shapes": [[32, 15], [64, 15]]}, "divisible by 16"),
    ],
)
def test_a5_model_rejects_unmodeled_contracts(attrs, message):
    with pytest.raises(ValueError, match=message):
        _operator(**attrs)._input_check()


def test_small_end_to_end_run_has_no_fallbacks_or_placeholders():
    result = _operator().run()
    assert result.latency > 0
    assert result._diagnostics["costmodel"]["fallbacks"] == []
    assert result._diagnostics["costmodel"]["placeholders"] == []
    assert result.tuning_result["event_summary"]["op_counts"]["load_data"] > 0
    assert result.tuning_result["event_summary"]["op_counts"]["mmad"] > 0


@pytest.mark.parametrize(
    ("arch", "dtype", "x2", "transpose_x2", "module"),
    [
        (ArchName.N910B1, "FP16", [64, 32], False, "ops.eng.matmul_l0.a2a3.operator"),
        (ArchName.N950PR_9599, "BF16", [32, 64], True, "ops.eng.matmul_l0.a5.operator"),
    ],
)
def test_registry_dispatches_matmul_formal_inputs_by_architecture(
    arch, dtype, x2, transpose_x2, module,
):
    from core.common.entity import BackendType, OpType
    from core.common.op_registry import init_registry, op_registry

    init_registry()
    handler = op_registry.get_handler(OpType.MatMul, BackendType.ENG)
    inputs = handler.op_input_convert({
        "target": BuiltinHardwareTarget(arch, aic_core_num=2),
        "input_shapes": [[32, 64], x2],
        "output_shapes": [[32, 32]],
        "input_dtypes": [dtype, dtype],
        "output_dtypes": [dtype],
        "extra_param": {
            "transpose_x2": transpose_x2,
            "tuning_candidates": [{"tm": 32, "tn": 32, "tk1": 64, "tk0": 64}],
        },
    })
    op = handler(inputs)
    assert type(op).__module__ == module
    op._input_check()
    assert op.run().latency > 0
