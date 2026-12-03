"""Select count tensor/tensor: compiled predicate path and advancing UB views."""
from dataclasses import asdict

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from vfsimulator.api.tilesim.adapter import program_to_canonical


def _select(dtype, count):
    width = 256 // dtype.size
    extent = ((count + width - 1) // width) * width
    operands = [TileEntity(name, dtype, MemLoc.UB, [extent]) for name in ('a', 'b')]
    operands.append(TileEntity('selector', DType.UINT8, MemLoc.UB, [max(32, extent // 8)]))
    op = TileOpEntity(
        'select_count', TileOpCode.SELECT, operands,
        [TileEntity('dst', dtype, MemLoc.UB, [extent])],
        TileOpContext(load_arc_config('950PR_9599'), 1, False, False),
        attrs={'count': count, 'sel_mode': 'VSEL_TENSOR_TENSOR_MODE'},
    )
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    assert len(result.cce_list) == 1  # No legacy counter-mode setup or event pairs.
    return result.cce_list[0].vf_entity


def _source_ops(nodes):
    return [node.attrs.get('source_op', node.name) for node in nodes]


@pytest.mark.parametrize('count', [64, 65, 128, 129, 256, 257])
def test_fp32_pair_and_odd_tail_match_select_mode2_level2(count):
    segment = _select(DType.FP32, count)
    repeats = (count + 63) // 64
    assert segment.attrs['source_impl'] == 'SelectMode2Level2'
    assert segment.body[0].attrs['source_op'] == 'PSET_B8'
    loops = segment.body[1:]
    if repeats // 2:
        pair = loops[0]
        assert pair.count == repeats // 2
        assert _source_ops(pair.body) == [
            'PLDS', 'PINTLV_B16', 'PLT_B32', 'VLDS', 'VLDS', 'VSEL', 'VSTS',
            'PLT_B32', 'VLDS', 'VLDS', 'VSEL', 'VSTS',
        ]
        assert pair.body[5].src[-1] == pair.body[1].dst[0]
        assert pair.body[10].src[-1] == pair.body[1].dst[1]
        packed_memory = segment.values[pair.body[0].src[0]]
        assert packed_memory.storage_object_id == 'selector'
        assert packed_memory.offsets == ('select_pair_i * 16',)
    if repeats % 2:
        tail = loops[-1]
        assert tail.count == 1
        assert _source_ops(tail.body) == ['PLDS', 'PUNPACK', 'PLT_B32', 'VLDS', 'VLDS', 'VSEL', 'VSTS']
        assert segment.values[tail.body[0].src[0]].offsets == ((repeats // 2) * 16,)
        assert segment.values[tail.body[-1].dst[0]].offsets == ((repeats // 2) * 128,)


def _dynamic_accesses(nodes, bindings=None):
    """Read the canonical program consumed by VFSim, resolving affine indices."""
    bindings = bindings or {}
    for node in nodes:
        if 'body' in node:
            induction = node['induction']
            for iteration in range(node['count']):
                environment = dict(bindings)
                environment[induction['variable_id']] = induction['start'] + iteration * induction['step']
                yield from _dynamic_accesses(node['body'], environment)
        else:
            for operand in (*node['inputs'], *node['outputs']):
                memory = operand['memory_access']
                if memory:
                    offset = memory['offset']
                    position = offset['constant'] + sum(term['coefficient'] * bindings[term['variable_id']] for term in offset['terms'])
                    yield memory['base_object_id'], position


@pytest.mark.parametrize(('dtype', 'count'), [(DType.FP32, 257), (DType.FP16, 513)])
def test_final_submitted_program_preserves_every_vector_address(dtype, count):
    segment = _select(dtype, count)
    program = vf_ir_to_vfsim_program(segment)
    canonical = asdict(program_to_canonical(program))
    accesses = list(_dynamic_accesses(canonical['context']))
    width = 256 // dtype.size
    expected = list(range(0, ((count + width - 1) // width) * width, width))
    for allocation in ('a', 'b', 'dst'):
        assert [offset for storage, offset in accesses if storage == allocation] == expected
    # Predicate instructions remain explicit diagnostics and are not replaced
    # with an unrelated numeric load to obtain a cycle result.
    assert not any(storage == 'selector' for storage, _ in accesses)
    if dtype is DType.FP16:
        loop = segment.body[0]
        assert loop.count == 5
        assert _source_ops(loop.body) == ['PLDS', 'PLT_B16', 'VLDS', 'VLDS', 'VSEL', 'VSTS']
        assert segment.values[loop.body[0].src[0]].offsets == ('select_vector_i * 16',)
