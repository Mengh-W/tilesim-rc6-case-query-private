from __future__ import annotations

import warnings

import pytest

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.pipeline.basic_operator import OperatorExtraParam, OperatorInput
from ops.eng.abs.a2a3 import EngAbs
from ops.eng.add.a2a3 import EngAdd
from ops.eng.div.a2a3 import EngDiv
from ops.eng.equal.a2a3 import EngEqual
from ops.eng.gelu.a2a3 import EngGelu
from ops.eng.greater_equal.a2a3 import EngGreaterEqual
from ops.eng.log.a2a3 import EngLog
from ops.eng.mul.a2a3 import EngMul
from ops.eng.softmax.a2a3 import EngSoftmax
from ops.eng.swish.a2a3 import EngSwish


ARC_CONFIG = BuiltinHardwareTarget(ArchName.N910B1)


def _op_input(input_count: int, row: int = 130, col: int = 64) -> OperatorInput:
    return OperatorInput(
        target=BuiltinHardwareTarget(ARC_CONFIG.arch, aiv_core_num=2),
        input_shapes=[[row, col]] * input_count,
        output_shapes=[[row, col]],
        input_dtypes=[DType.FP16] * input_count,
        output_dtypes=[DType.FP16],
        layout_format="ND",
        param=OperatorExtraParam(),
    )


@pytest.mark.parametrize(
    ("op_cls", "op_name"),
    [
        (EngAdd, "add"),
        (EngMul, "mul"),
        (EngDiv, "div"),
        (EngEqual, "equal"),
        (EngGreaterEqual, "greater_equal"),
    ],
)
def test_binary_vec_ops_use_dsl_tilelang_style_lane_split(op_cls, op_name):
    assert getattr(op_cls, "operator_dsl", None) is not None

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = op_cls(_op_input(2)).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"][op_name] == 2
    assert result.data_transfer["GM_2_UB"] == 2 * 130 * 64 * DType.FP16.size
    assert result.data_transfer["UB_2_GM"] == 130 * 64 * DType.FP16.size
    assert sorted({event["lane"] for event in result.trace if event["lane"] is not None}) == [0, 1]


@pytest.mark.parametrize(
    ("op_cls", "op_name"),
    [
        (EngAbs, "abs"),
        (EngLog, "log"),
    ],
)
def test_unary_vec_ops_use_dsl_tilelang_style_lane_split(op_cls, op_name):
    assert getattr(op_cls, "operator_dsl", None) is not None

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = op_cls(_op_input(1)).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"][op_name] == 2
    assert result.data_transfer["GM_2_UB"] == 130 * 64 * DType.FP16.size
    assert result.data_transfer["UB_2_GM"] == 130 * 64 * DType.FP16.size
    assert sorted({event["lane"] for event in result.trace if event["lane"] is not None}) == [0, 1]


def test_softmax_uses_dsl_reduce_broadcast_chain_without_empty_lane():
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = EngSoftmax(_op_input(1)).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"] == {
        "copy": 6,
        "cast": 6,
        "reduce_max": 3,
        "broadcast": 6,
        "sub": 3,
        "exp": 3,
        "reduce_sum": 3,
        "div": 3,
    }
    assert result.data_transfer["GM_2_UB"] == 130 * 64 * DType.FP16.size
    assert result.data_transfer["UB_2_GM"] == 130 * 64 * DType.FP16.size
    assert len(result.tuning_result["schedule"]["subtask_order"]) == 3
    assert sorted({event["lane"] for event in result.trace if event["lane"] is not None}) == [0, 1]


def test_swish_uses_dsl_exp_div_chain():
    op_input = _op_input(1)
    op_input.input_shapes.append([1])
    op_input.input_dtypes.append(DType.FP16)

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = EngSwish(op_input).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"] == {
        "copy": 6,
        "cast": 6,
        "broadcast": 2,
        "exp": 2,
        "div": 4,
        "add": 2,
    }
    assert result.data_transfer["GM_2_UB"] == 130 * 64 * DType.FP16.size + 2 * DType.FP16.size
    assert result.data_transfer["UB_2_GM"] == 130 * 64 * DType.FP16.size


def test_gelu_uses_dsl_muls_exp_div_chain():
    op_input = _op_input(1)
    op_input.input_shapes.extend([[1], [1]])
    op_input.input_dtypes.extend([DType.FP16, DType.FP16])

    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        result = EngGelu(op_input).run()

    assert not [item for item in captured if issubclass(item.category, DeprecationWarning)]
    assert result.latency > 0
    assert result.tuning_result["event_summary"]["op_counts"] == {
        "copy": 8,
        "cast": 8,
        "broadcast": 2,
        "muls": 2,
        "exp": 2,
        "add": 2,
        "div": 2,
    }
    assert result.data_transfer["GM_2_UB"] == 130 * 64 * DType.FP16.size + 4 * DType.FP16.size
    assert result.data_transfer["UB_2_GM"] == 130 * 64 * DType.FP16.size
