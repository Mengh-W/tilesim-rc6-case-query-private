# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.

from core.backend.engineering_costmodel.op_model.sparse_flash_attention import SparseFlashAttention
from core.common.entity import DType


SFA_SHAPES = [
    [32, 16, 512],
    [2199, 128, 1, 512],
    [2199, 128, 1, 512],
    [32, 1, 2048],
    [32, 32],
    [32],
    [32],
    [32, 16, 64],
    [2199, 128, 1, 64],
]


def test_critical_core_task_count_matches_cann_balance_split():
    task_count = SparseFlashAttention._critical_core_task_count

    assert task_count(8, 20) == 1
    assert task_count(32, 20) == 2
    assert task_count(48, 20) == 3
    assert task_count(64, 20) == 4


def test_critical_core_pipeline_pays_fill_and_drain_once():
    pipeline_time = SparseFlashAttention._critical_core_pipeline_time

    assert pipeline_time(81, 1, 4) == 81
    assert pipeline_time(81, 3, 4) == 189


def test_shape_upper_bound_matches_cann_sparse_and_page_attention_limits():
    shapes = [shape.copy() for shape in SFA_SHAPES]

    assert SparseFlashAttention._shape_s2_upper_bound(shapes) == 2048

    shapes[4] = [32, 4]
    assert SparseFlashAttention._shape_s2_upper_bound(shapes) == 512


def test_section_dependencies_follow_cann_preload_pipeline():
    model = SparseFlashAttention(DType.BF16, DType.BF16)
    model._SparseFlashAttention__parse_shapes(SFA_SHAPES)
    tiling = model.get_tiling_strategy(SFA_SHAPES)
    assert tiling[0].core_num == 2
    assert tiling[1].core_num == 1
    assert tiling[3].core_num == 1
    assert tiling[5].core_num == 1
    model._SparseFlashAttention__generate_sections(tiling)

    vec1 = model.section_list[3]
    mm1 = model.section_list[1]
    mm1_rope = model.section_list[2]
    mm2 = model.section_list[4]
    vec2 = model.section_list[5]

    assert mm1.m == 16
    assert mm1_rope.m == 16
    assert vec1.m == 8
    assert mm2.m == 16
    assert vec2.m == 8
    assert vec1.input_dependency == {0: "2_-1"}
    assert mm2.input_dependency == {0: "3_-1", 1: "0_-1"}
    assert vec2.input_dependency == {0: "4_-1"}
