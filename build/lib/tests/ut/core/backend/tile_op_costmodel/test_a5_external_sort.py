# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Startup/repeat completion timing for VF-external UB sorting on 950PR_9599/9579."""
from unittest.mock import patch

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import predict_cce_cycles
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


def make(opcode, attrs, count=512, arch='950PR_9599'):
    def ub(name):
        return TileEntity(name, DType.FP32, MemLoc.UB, [count])
    inputs = [ub('keys'), ub('indices')]
    if opcode is TileOpCode.MRGSORT and not attrs.get('packed_pairs'):
        inputs += [ub('queue2'), ub('queue3')]
    return TileOpEntity('sort', opcode, inputs, [ub('pairs')],
                        TileOpContext(load_arc_config(arch), 1, True, False), attrs=attrs)


@pytest.mark.parametrize('arch,clock', [('950PR_9599', 1800), ('950PR_9579', 1650)])
@pytest.mark.parametrize('repeat', [0, 1, 2, 255])
def test_sort32_completion_without_vf_overhead(repeat, arch, clock):
    with patch('vfsimulator.predict_from_program', side_effect=AssertionError('sort is outside VF')):
        result = tile_op_dispatch(make(TileOpCode.SORT32, {'repeat_time': repeat}, arch=arch), TileOpType.ASCEND_C_API)
    assert result.cycles == 35 + repeat * 16
    assert result.latency == pytest.approx((35 + repeat * 16) / clock)
    assert result.unit_latency == {CoreUnit.VEC: result.latency}
    assert result.metadata['external_sort_instructions'][0]['execution_domain'] == 'outside_vf'


@pytest.mark.parametrize('arch,clock', [('950PR_9599', 1800), ('950PR_9579', 1650)])
@pytest.mark.parametrize('groups', [2, 3, 4])
@pytest.mark.parametrize('repeat', [0, 1, 2])
def test_merge_preserves_active_queues_and_prices_repeat(groups, repeat, arch, clock):
    attrs = {'repeat_time': repeat, 'valid_bit': (1 << groups) - 1,
             'element_lengths': [32] * groups + [0] * (4 - groups)}
    with patch('vfsimulator.predict_from_program', side_effect=AssertionError('sort is outside VF')):
        result = tile_op_dispatch(make(TileOpCode.MRGSORT, attrs, arch=arch), TileOpType.ASCEND_C_API)
    assert result.cycles == 41 + repeat * 64
    assert result.latency == pytest.approx((41 + repeat * 64) / clock)


@pytest.mark.parametrize('count,cycles', [(32, 51), (64, 172), (96, 188), (128, 204),
                                         (160, 325), (288, 453)])
def test_sort_pairs_merge_tree_and_singleton_carry(count, cycles):
    result = tile_op_dispatch(make(TileOpCode.SORT, {'packed_pairs': True, 'count': count},
                                  count=count * 2), TileOpType.ASCEND_C_API)
    assert result.cycles == cycles
    assert result.vf_entity is None
    assert all(item.vf_entity is None for item in result.cce_list)


@pytest.mark.parametrize('groups,cycles', [(1, 0), (2, 105), (3, 105), (4, 105), (5, 210), (9, 274)])
def test_selected_queue_tree(groups, cycles):
    result = tile_op_dispatch(make(TileOpCode.MRGSORT,
        {'packed_pairs': True, 'queue_count': groups, 'queue_length': 32}, count=groups * 64), TileOpType.ASCEND_C_API)
    assert result.cycles == cycles


def test_no_profile_or_missing_merge_semantics_is_not_silently_estimated():
    arc = load_arc_config('950PR_9599')
    with pytest.raises(ValueError, match='valid_bit'):
        predict_cce_cycles(arc, [CceInst(VInst.VMS4V2, DType.FP32, 1)])
    arc.performance_models.pop('external_sort')
    with pytest.raises(NotImplementedError, match='unavailable'):
        predict_cce_cycles(arc, [CceInst(VInst.VBS32, DType.FP32, 1)])


def test_suspension_mode_is_not_a_fixed_complete_merge():
    with pytest.raises(NotImplementedError, match='suspension'):
        tile_op_dispatch(make(TileOpCode.MRGSORT,
            {'repeat_time': 1, 'valid_bit': 15, 'element_lengths': [32] * 4,
             'if_exhausted_suspension': True}), TileOpType.ASCEND_C_API)


def test_large_sort_chunks_repeat_limit_and_batches_each_merge_level():
    result = tile_op_dispatch(make(TileOpCode.SORT,
        {'packed_pairs': True, 'count': 8192}, count=16384), TileOpType.ASCEND_C_API)
    sorts = [item for item in result.cce_list if item.inst is VInst.VBS32]
    merges = [item for item in result.cce_list if item.inst is VInst.VMS4V2]
    assert [item.repeat for item in sorts] == [255, 1]
    assert [item.repeat for item in merges] == [64, 16, 4, 1]
    assert result.cycles == 9770
