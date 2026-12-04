"""Unpriced source semantics must not return a successful zero-cost TileOp."""
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


@pytest.fixture(scope='module')
def ctx():
    return TileOpContext(load_arc_config('950DT_9582'), 1, False, False)


def copy_op(ctx, opcode, attrs):
    return TileOpEntity('copy', opcode, [TileEntity('src', DType.BF16, MemLoc.GM, [256])],
                        [TileEntity('dst', DType.BF16, MemLoc.UB, [256])], ctx, attrs=attrs)


@pytest.mark.parametrize('opcode', [TileOpCode.DATA_COPY, TileOpCode.DATA_COPY_PAD])
@pytest.mark.parametrize('attrs', [{'transport': 'remote_window'}, {'transport': 'remote_window', 'block_count': 'runtime_count'},
                                  {'block_count': 'runtime_count'}, {'atomic': True}])
def test_unpriced_copy_is_rejected(ctx, opcode, attrs):
    with pytest.raises(NotImplementedError, match='unpriced|Unresolved dynamic'):
        tile_op_dispatch(copy_op(ctx, opcode, attrs), TileOpType.ASCEND_C_API)


@pytest.mark.parametrize('opcode', [TileOpCode.DATA_COPY, TileOpCode.DATA_COPY_PAD])
def test_static_local_copy_still_priced(ctx, opcode):
    result = tile_op_dispatch(copy_op(ctx, opcode, {'block_count': 1, 'block_len': 16 if opcode is TileOpCode.DATA_COPY else 512}), TileOpType.ASCEND_C_API)
    assert result.latency > 0


@pytest.mark.parametrize('opcode,attrs', [(TileOpCode.SUM, {}), (TileOpCode.CUMSUM_ASCEND_C, {}),
    (TileOpCode.DUPLICATE, {'count': 'runtime_count'}),
    (TileOpCode.DUPLICATE, {'overload': 'mask', 'repeat_time': 'runtime_count'}),
    (TileOpCode.MINS, {'count': 'runtime_count'}),
    (TileOpCode.REDUCE_SUM, {'overload': 'count', 'count': 'runtime_count'}),
    (TileOpCode.SOURCE_EVENT, {})])
def test_unpriced_compute_is_rejected(ctx, opcode, attrs):
    src = TileEntity('src', DType.FP32, MemLoc.UB, [256])
    dst = TileEntity('dst', DType.FP32, MemLoc.UB, [256])
    op = TileOpEntity('unpriced', opcode, [src], [dst], ctx, attrs=attrs)
    with pytest.raises(NotImplementedError, match='unpriced|structural annotation'):
        tile_op_dispatch(op, TileOpType.ASCEND_C_API)
