"""A5 GetTensorC must dispatch the supported Fixpipe child, without timing."""
from dataclasses import replace

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


def test_a5_get_tensor_c_preserves_fixpipe_config_and_boundary():
    op = TileOpEntity('get_c', TileOpCode.MATMUL_GET_TENSOR_C,
                      [TileEntity('acc', DType.FP32, MemLoc.L0C, [32, 16])],
                      [TileEntity('out', DType.FP32, MemLoc.GM, [32, 16])],
                      TileOpContext(load_arc_config('950PR_9599'), 1, False, False))
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    child = replace(op, opcode=TileOpCode.FIXPIPE, attrs={
        'm_size': 32, 'n_size': 16, 'src_stride': 32, 'dst_stride': 16,
        'nd_num': 1, 'src_nd_stride': 0, 'dst_nd_stride': 0,
        'format': 'ROW_MAJOR', 'quant_pre': 'NoQuant',
    })
    expected = tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=1)
    assert result.cce_list == expected.cce_list
    assert result.cycles == result.latency == 0
    assert any(i.inst is VInst.COPY_MTX_CC_TO_GM for i in result.cce_list)
    assert any(i.inst is VInst.PIPE_BARRIER for i in result.cce_list)
    assert 'remaining_gap' in result.metadata
