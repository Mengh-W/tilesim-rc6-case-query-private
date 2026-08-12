# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import pytest

from core.backend.engineering_costmodel.op_model.lightning_indexer import LightningIndexer
from core.backend.engineering_costmodel.core.aicore_costmodel import AICoreCostModel
from core.backend.engineering_costmodel.core.tiling_and_core_split.tiling_strategy_register import TilingParam
from core.common.entity import DType, ResultKey
from core.config.arc_spec import load_arc_config


def test_arch22_vector_group_uses_16_head_reduce_tree():
    weight_ops = LightningIndexer._LightningIndexer__generate_combo_weight_mm(16, 512)
    reduce_ops = LightningIndexer._LightningIndexer__generate_group_reduce_combo(16, 512)

    assert len(weight_ops) == 16
    assert len(reduce_ops) == 4


def test_arch22_merge_sort_uses_internal_topk_for_small_output():
    model = LightningIndexer(DType.BF16, DType.INT32, [[1, 1, 128]])
    first_block_ops = model._LightningIndexer__generate_combo_merge_sort(512, 0, 128)
    fourth_block_ops = model._LightningIndexer__generate_combo_merge_sort(512, 3, 128)

    assert len(first_block_ops) == 3
    assert len(fourth_block_ops) == 5


def test_single_element_sequence_lengths_are_normalized():
    model = LightningIndexer(
        DType.BF16,
        DType.INT32,
        [[2048, 1, 2048]],
        q_len=[2048],
        kv_len=(1453,),
    )

    assert model.q_len == 2048
    assert model.kv_len == 1453
    assert model.q_lens == [2048]
    assert model.kv_lens == [1453]


def test_tnd_actual_query_lengths_are_converted_from_prefix_sums():
    model = LightningIndexer(
        DType.BF16,
        DType.INT32,
        [[4096, 1, 2048]],
        actual_seq_lengths_query=[2048, 4096],
        actual_seq_lengths_key=[2048, 2048],
        layout_query="TND",
        layout_key="PA_BSND",
    )

    assert model.q_lens == [2048, 2048]
    assert model.kv_lens == [2048, 2048]
    assert model.q_len is None
    assert model.kv_len is None


@pytest.mark.parametrize("name,value", [
    ("q_len", []),
    ("kv_len", 0),
])
def test_invalid_sequence_lengths_are_rejected(name, value):
    kwargs = {name: value}

    with pytest.raises(ValueError, match=rf"LightningIndexer {name} must"):
        LightningIndexer(DType.BF16, DType.INT32, [[2048, 1, 2048]], **kwargs)


@pytest.mark.parametrize("name,value,layout_key", [
    ("q_len", [1024, 1024], None),
    ("kv_len", [1024, 1024], "TND"),
])
def test_invalid_prefix_sequence_lengths_are_rejected(name, value, layout_key):
    kwargs = {name: value}
    if layout_key is not None:
        kwargs["layout_key"] = layout_key

    with pytest.raises(ValueError, match=rf"LightningIndexer {name} prefix sums must be"):
        LightningIndexer(DType.BF16, DType.INT32, [[2048, 1, 2048]], **kwargs)


def test_pa_prefill_uses_source_task_pipeline_instead_of_generic_gemm_tiles():
    shapes = [[4096, 64, 128], [1065, 128, 1, 128], [4096, 64], [1], [1], [1, 36]]
    tiling = [
        TilingParam(128, 128, 128, 128, 128, 128, 128, 20, 1),
        TilingParam(0, 0, 0, 32, 512, 0, 0, 40, 1),
    ]
    aicore = AICoreCostModel(load_arc_config("core/config/arc_config/910B4-1/910B4-1.yaml"))
    source_model = LightningIndexer(
        DType.BF16,
        DType.INT32,
        [[4096, 1, 128]],
        actual_seq_lengths_query=[4096],
        actual_seq_lengths_key=[2048],
        layout_query="TND",
        layout_key="PA_BSND",
        block_table=[[0] * 36],
    )
    generic_model = LightningIndexer(DType.BF16, DType.INT32, [[4096, 1, 128]])

    source_result = source_model.time_predict(shapes, tiling, aicore)
    generic_result = generic_model.time_predict(shapes, tiling, aicore)

    assert source_result[ResultKey.CORE_TIME] == source_result[ResultKey.AIC_TIME]
    assert source_result[ResultKey.FIXPIPE_TIME] < source_result[ResultKey.CORE_TIME]
    assert source_result[ResultKey.CORE_TIME] < generic_result[ResultKey.CORE_TIME]
