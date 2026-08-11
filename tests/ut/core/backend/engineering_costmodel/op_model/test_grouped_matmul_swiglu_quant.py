import pytest

from api.operator_api import op_latency_predict_engineering as api
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.op_model.grouped_matmul_swiglu_quant import (
    GroupedMatmulSwigluQuant,
)
from core.common.entity import DType, OpType, ResultKey
from core.config.arc_spec import load_arc_config


SHAPES_SMALL = [
    [1024, 7168],
    [2, 128, 448, 16, 32],
    [2, 4096],
    [1024],
    [2],
]


def _model(group_list):
    return GroupedMatmulSwigluQuant(
        DType.INT8,
        DType.INT8,
        group_list=group_list,
        input_dtypes=[
            DType.INT8,
            DType.INT8,
            DType.FP32,
            DType.FP32,
            DType.INT64,
        ],
    )


def test_a2_a3_host_tiling_limits_for_gap_shape():
    # 192 KiB UB and N=4096 follow CalMaxRowInUb in the arch22 host source.
    assert GroupedMatmulSwigluQuant._max_process_rows(192 * 1024, 4096) == 4
    # The A8W8 workspace limit is 64 MiB, double-buffered, with INT32 output.
    assert GroupedMatmulSwigluQuant._m_limit(4096) == 2048


def test_runtime_group_list_controls_work_instead_of_allocated_m():
    model = _model([4, 8])
    _, _, _, group_sizes = model._validate(SHAPES_SMALL)
    assert group_sizes == [4, 4]
    assert sum(group_sizes) == 8


def test_split_workspace_preserves_expert_boundaries():
    chunks = GroupedMatmulSwigluQuant._split_groups([1043, 1046], 2048)
    assert chunks == [[1043, 1005], [0, 41]]


def test_missing_runtime_group_list_is_not_inferred_from_capacity():
    with pytest.raises(ValueError, match="requires runtime group_list"):
        _model([])._validate(SHAPES_SMALL)


def test_prediction_runs_both_a2_a3_workspace_branches():
    arc_config = load_arc_config("core/config/arc_config/910B4-1/910B4-1.yaml")
    aicore = AICoreCostModel(arc_config)

    small_model = _model([4, 8])
    small_tiling = small_model.get_tiling_strategy(SHAPES_SMALL)
    api._fix_core_num(small_tiling, 20, small_model.op_type)
    small = small_model.time_predict(SHAPES_SMALL, small_tiling, aicore)

    split_shapes = [list(shape) for shape in SHAPES_SMALL]
    split_shapes[0] = [262272, 7168]
    split_shapes[3] = [262272]
    split_model = _model([1043, 2089])
    split_tiling = split_model.get_tiling_strategy(split_shapes)
    api._fix_core_num(split_tiling, 20, split_model.op_type)
    split = split_model.time_predict(split_shapes, split_tiling, aicore)

    assert small[ResultKey.CORE_TIME] > 0
    assert split[ResultKey.CORE_TIME] > small[ResultKey.CORE_TIME]
    assert split[ResultKey.AIC_TIME] > 0
    assert split[ResultKey.AIV_TIME] > 0


def test_classic_api_registration():
    assert api.function_mapping[OpType.GroupedMatmulSwigluQuant] is GroupedMatmulSwigluQuant
