"""Count templates must retain changing addresses and mask count state."""
import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.continuous import tensor_value, reg_value
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder
from core.backend.tile_op_costmodel.ascend_c_api.reg_api.load_align import lower_reg_load_align
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@pytest.mark.parametrize('dtype,lanes', [(DType.FP16, 128), (DType.FP32, 64)])
@pytest.mark.parametrize('api', ['ADD', 'SUB', 'MUL', 'DIV', 'MAX', 'MIN', 'ABS', 'EXP', 'LN', 'SQRT', 'RELU'])
def test_loop_address_and_mask_count(api, dtype, lanes):
    n = lanes + 1
    a = TileEntity('a', dtype, MemLoc.UB, [1, n], start_addr=1024,
                   offset=[1, 3], raw_magic='allocation', raw_shape=[4, 1024])
    b = TileEntity('b', dtype, MemLoc.UB, [1, n], start_addr=16384)
    dst = TileEntity('dst', dtype, MemLoc.UB, [1, n], start_addr=32768)
    binary = api in {'ADD', 'SUB', 'MUL', 'DIV', 'MAX', 'MIN'}
    op = TileOpEntity(api, TileOpCode[api], [a, b] if binary else [a], [dst],
                      TileOpContext(load_arc_config('950PR_9599'), 1, False, False),
                      attrs={'count': n, 'overload': 'count'})
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    vf = result.cce_list[0].vf_entity
    loop = vf.body[0]
    assert loop.count == 2
    assert vf.attrs['scalar_value_sreg'] == n
    load = loop.body[1]
    src = vf.values[load.src[0]]
    assert src.storage_object_id == 'allocation'
    assert src.offsets == (f'(1027) + {loop.name} * {lanes}',)
    assert src.storage_shape == (4096,)
    mask = loop.body[0]
    assert mask.src == [mask.dst[1]]
    assert loop.body[-1].src[-1] == mask.dst[0]


@pytest.mark.parametrize('second_storage,second_base', [('b', 0), ('a', 256)])
def test_same_named_views_do_not_merge_storage_or_base(second_storage, second_base):
    builder = VfSegmentBuilder()
    a = tensor_value(TileEntity('a', DType.FP32, MemLoc.UB, [64], start_addr=0), fallback_name='view', builder=builder)
    b = tensor_value(TileEntity(second_storage, DType.FP32, MemLoc.UB, [64], start_addr=second_base), fallback_name='view', builder=builder)
    reg0 = reg_value(DType.FP32, 'r0', builder=builder)
    reg1 = reg_value(DType.FP32, 'r1', builder=builder)
    vf = builder.build([lower_reg_load_align(reg0, a), lower_reg_load_align(reg1, b)], dtype='fp32')
    x, y = (vf.values[node.src[0]] for node in vf.body)
    assert x.value_id != y.value_id
    assert (x.storage_object_id, y.storage_object_id) == ('a', second_storage)
    assert (builder.byte_base(a), builder.byte_base(b)) == (0, second_base)
