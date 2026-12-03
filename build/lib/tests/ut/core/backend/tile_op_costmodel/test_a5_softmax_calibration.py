"""Regressions from dav_3510 compiled FP32 K=64 normalization kernels."""
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def program(opcode, rows=4, attrs=None):
    def tensor(name, shape):
        return TileEntity(name, DType.FP32, MemLoc.UB, shape)
    op = TileOpEntity(
        'broadcast_stats', opcode, [tensor('x', [rows, 64])],
        [tensor('y', [rows, 64]), tensor('sum', [rows, 8]), tensor('max', [rows, 8])],
        TileOpContext(load_arc_config('950PR_9599'), 1, False, False), attrs=attrs or {},
    )
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1).cce_list[0].vf_entity
    return vf_ir_to_vfsim_program(segment)


@pytest.mark.parametrize('opcode', [TileOpCode.SOFTMAX, TileOpCode.SOFTMAX_FLASH_V2])
def test_default_stats_match_compiled_eight_lane_broadcast(opcode):
    p = program(opcode)
    loop = next(n for n in p.body if getattr(n, 'name', '') == 'rows_compute')
    # Compiled SingleSoftMaxGenericNDVFImpl: max broadcast-to-block, max
    # broadcast-to-vector, and sum broadcast-to-block; 11 body instructions.
    assert loop.count == 4
    assert len(loop.body) == 11
    duplicates = [n for n in loop.body if n.op == 'VDUP']
    assert len(duplicates) == 3
    stores = [n for n in loop.body if n.op == 'VSTS']
    assert len(stores) == 3
    assert all(n.config['store_dist'] == 'DIST_NORM' for n in stores)
    assert stores[0].src[-1] == stores[-1].src[-1] == duplicates[0].src[-1]
    assert p.config['output_broadcast'] is True
    assert p.config['stats_stride'] == 8


def test_softmax_submits_store_load_barrier_between_two_row_passes():
    p = program(TileOpCode.SOFTMAX)
    barrier = next(i for i, n in enumerate(p.body) if getattr(n, 'barrier', None) == 'VST_VLD')
    assert p.body[barrier-1].name == 'rows_compute'
    following = p.body[barrier+1]
    assert following.name == 'rows_normalize'
    assert [n.op for n in following.body] == ['VLDS', 'VDUP', 'VLDS', 'VDIV', 'VSTS']
    assert following.body[0].config['load_dist'] == 'DIST_NORM'


def test_flash_without_broadcast_keeps_compact_stats_and_has_no_normalize_pass():
    p = program(TileOpCode.SOFTMAX_FLASH_V2, attrs={'output_broadcast': False})
    loop = next(n for n in p.body if getattr(n, 'name', '') == 'rows_compute')
    assert len([n for n in loop.body if n.op == 'VDUP']) == 1
    stores = [n for n in loop.body if n.op == 'VSTS']
    assert stores[0].config['store_dist'] == stores[-1].config['store_dist'] == 'DIST_FIRST_ELEMENT_B32'
    assert not any(getattr(n, 'barrier', None) for n in p.body)
    assert p.config['stats_stride'] == 1
