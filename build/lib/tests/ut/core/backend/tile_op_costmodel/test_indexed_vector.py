"""Geometry and compatibility checks for structured vector cost estimates."""
from dataclasses import replace

import pytest

from core.arch import ArchName, load_arch_config
from core.backend.tile_op_costmodel import TileEntity, TileOpEntity, TileOpContext, predict_tileop
from core.backend.tile_op_costmodel.dispatcher import predict_tileop_with_selection
from core.backend.tile_op_costmodel.entity import TileOpModelSelection
from core.backend.tile_op_costmodel.plain_ops.vec_op import plain_simple_op_based_on_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode


def operation(opcode, shape, output_shapes, attrs):
    context = TileOpContext(load_arch_config(ArchName.N910B1), 1, False, False)
    src = TileEntity('src', DType.FP32, MemLoc.UB, shape)
    outputs = [TileEntity(f'dst{i}', DType.INT32 if i else DType.FP32, MemLoc.UB, s)
               for i, s in enumerate(output_shapes)]
    return TileOpEntity('test', opcode, [src], outputs, context, attrs)


def test_indexed_reduction_prices_index_work_and_independent_rows():
    request = operation(TileOpCode.REDUCE_MAX_WITH_INDEX, [1, 128], [[1,1], [1,1]], {'axis': 1, 'tie_break': 'left'})
    indexed = predict_tileop(tile_op=request)
    maximum = predict_tileop(tile_op=replace(request, opcode=TileOpCode.REDUCE_MAX,
                                            o_operand=request.o_operand[:1]))
    assert indexed.cycles > maximum.cycles > 0
    assert indexed.metadata['support_level'] == 'approx'
    bigger = operation(TileOpCode.REDUCE_MAX_WITH_INDEX, [8, 128], [[8,1], [8,1]], request.attrs)
    assert predict_tileop(tile_op=bigger).cycles > indexed.cycles
    with pytest.raises(ValueError, match='leftmost'):
        predict_tileop(tile_op=replace(request, attrs={'axis': 1, 'tie_break': 'right'}))


def test_transpose_partial_tiles_and_legacy_request():
    request = operation(TileOpCode.TRANSPOSE, [16,16], [[16,16]], {'permutation': [1,0]})
    small = predict_tileop(tile_op=request)
    partial = operation(TileOpCode.TRANSPOSE, [16,17], [[17,16]], request.attrs)
    assert predict_tileop(tile_op=partial).cycles == 2 * small.cycles > 0
    legacy = replace(request, attrs={})
    assert predict_tileop(tile_op=legacy).cycles == plain_simple_op_based_on_cce(legacy).cycles


def test_deinterleave_channels_and_workload_scaling():
    request = operation(TileOpCode.DEINTERLEAVE, [16,32], [[16,16]], {'channel': 0, 'channel_count': 2})
    first = predict_tileop(tile_op=request)
    other = predict_tileop(tile_op=replace(request, attrs={'channel': 1, 'channel_count': 2}))
    assert first.cycles == other.cycles > 0
    bigger = operation(TileOpCode.DEINTERLEAVE, [128,32], [[128,16]], request.attrs)
    assert predict_tileop(tile_op=bigger).cycles > first.cycles


@pytest.mark.parametrize('dtype', [DType.INT32, DType.INT64])
def test_supplied_indices_skip_generation_and_account_for_width(dtype):
    request = operation(TileOpCode.REDUCE_MAX_WITH_INDEX, [128], [[1], [1]], {'axis': 0})
    request.o_operand[1] = replace(request.o_operand[1], data_type_str=dtype)
    generated = predict_tileop(tile_op=request)
    labels = replace(request.i_operand[0], data_type_str=dtype, magic='labels')
    supplied = predict_tileop(tile_op=replace(request, i_operand=[request.i_operand[0], labels]))
    assert supplied.metadata['indices_source'] == 'input'
    assert supplied.metadata['index_bits'] == dtype.size * 8
    assert supplied.metadata['index_generation_cycles'] == 0
    assert generated.cycles - supplied.cycles == pytest.approx(generated.metadata['index_generation_cycles'])
    assert generated.cycles > supplied.cycles > 0


def test_int64_index_processing_costs_more_than_int32():
    request = operation(TileOpCode.REDUCE_MAX_WITH_INDEX, [128], [[1], [1]], {'axis': 0})
    small = predict_tileop(tile_op=request)
    request.o_operand[1] = replace(request.o_operand[1], data_type_str=DType.INT64)
    assert predict_tileop(tile_op=request).cycles > small.cycles


@pytest.mark.parametrize('version,permutation,status', [(0, True, 'real'), (1, False, 'real'), (1, True, 'approximation')])
def test_transpose_selected_status_and_v0_compatibility(version, permutation, status):
    request = operation(TileOpCode.TRANSPOSE, [16, 16], [[16,16]], {'permutation': [1,0]} if permutation else {})
    result = predict_tileop_with_selection(tile_op=request, arch=ArchName.N910B1,
                                           selection=TileOpModelSelection(version=version))
    assert result.metadata.to_dict()['status'] == status
    if version == 0 or not permutation:
        assert result.latency.cycles == plain_simple_op_based_on_cce(request).cycles
