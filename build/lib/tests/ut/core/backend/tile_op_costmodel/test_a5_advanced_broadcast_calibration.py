"""Compiled mask-free broadcasts must reach VFSim as VBR, not VDUP."""
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.backend.vf_costmodel.vf_program import vf_ir_to_vfsim_program
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def leaves(body):
    return [leaf for node in body for leaf in (leaves(node.body) if hasattr(node, 'body') else [node])]


@pytest.mark.parametrize('dtype', [DType.FP16, DType.FP32])
@pytest.mark.parametrize('opcode', [TileOpCode.ARITH_PROGRESSION, TileOpCode.EXP, TileOpCode.POWER])
def test_advanced_implicit_all_broadcast_reaches_typed_program(dtype, opcode):
    src = TileEntity('src', dtype, MemLoc.UB, [256])
    dst = TileEntity('dst', dtype, MemLoc.UB, [256])
    attrs = {'count': 64, 'cal_count': 64}
    inputs = [src]
    if opcode is TileOpCode.ARITH_PROGRESSION:
        inputs = []
        attrs.update(first_value=.5, common_diff=.125)
    elif opcode is TileOpCode.EXP:
        inputs.append(TileEntity('scratch', DType.UINT8, MemLoc.UB, [4096]))
        attrs.update(tmp_buffer_mode='explicit', tmp_buffer_bytes=4096, taylor_expand_level=3)
    else:
        inputs.append(TileEntity('exponent', dtype, MemLoc.UB, [256]))
    op = TileOpEntity('broadcast', opcode, inputs, [dst],
                      TileOpContext(load_arc_config('950PR_9599'), 1, False, False), attrs=attrs)
    segment = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API,
                                  version=2 if opcode is TileOpCode.EXP else 1).cce_list[0].vf_entity
    program = vf_ir_to_vfsim_program(segment)
    instructions = leaves(program.body)
    broadcasts = [node for node in instructions if getattr(node, 'op', None) == 'VBR']
    assert len(broadcasts) == (1 if opcode is TileOpCode.ARITH_PROGRESSION else 3)
    assert not any(getattr(node, 'op', None) == 'VDUP' for node in instructions)
    for broadcast in broadcasts:
        assert len(broadcast.src) == 1 and len(broadcast.dst) == 1
        assert program.values[broadcast.src[0]].storage.value == 'Scalar'
        assert program.values[broadcast.dst[0]].storage.value == 'Register'
    if opcode is TileOpCode.POWER:
        assert [node.form for node in broadcasts] == ['b32', 'b32', 'fp32']
    elif opcode is TileOpCode.EXP:
        assert broadcasts[1].form == 'b32'  # +INF bit-pattern broadcast.
