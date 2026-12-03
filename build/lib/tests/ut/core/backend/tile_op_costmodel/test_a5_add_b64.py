"""B64 Add must expose word pairs, carry flow and both masked stores."""
import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


@pytest.mark.parametrize('dtype', [DType.INT64, DType.UINT64])
@pytest.mark.parametrize('count', [1, 63, 64, 65, 257])
def test_word_carry_mask_and_address_flow(dtype, count):
    tensors = [TileEntity(name, dtype, MemLoc.UB, [count], start_addr=base,
                          raw_magic=name + '_allocation', raw_shape=[1024], offset=[3])
               for name, base in [('a', 0), ('b', 8192), ('dst', 16384)]]
    op = TileOpEntity('add', TileOpCode.ADD, tensors[:2], tensors[2:],
                      TileOpContext(load_arc_config('950PR_9599'), 1, False, False),
                      attrs={'count': count})
    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API, version=1)
    vf = result.cce_list[0].vf_entity
    loop = vf.body[0]
    assert loop.count == (count + 63) // 64
    assert [n.attrs['source_op'] for n in loop.body] == [
        'PLT_B32', 'VLDS_DIST_DINTLV_B32', 'VLDS_DIST_DINTLV_B32',
        'VADDC', 'VADDCS', 'PINTLV_B32', 'VINTLV_B32', 'VSTS', 'VSTS']
    mask, a, b, lo, hi, pm, packed, st0, st1 = loop.body
    assert mask.src == mask.dst[1:]
    assert vf.attrs['scalar_value_' + mask.src[0]] == count
    assert lo.src == [a.dst[0], b.dst[0], mask.dst[0]]
    assert hi.src == [a.dst[1], b.dst[1], lo.dst[1], mask.dst[0]]
    assert hi.attrs['tied_operands'] == [{'src': 2, 'dst': 1}]
    assert pm.src == [mask.dst[0]] * 2
    assert packed.src == [lo.dst[0], hi.dst[0]]
    for i, store in enumerate([st0, st1]):
        assert store.src == [packed.dst[i], pm.dst[i]]
        memory = vf.values[store.dst[0]]
        assert memory.dtype == 'uint32'
        assert memory.storage_object_id == 'dst_allocation'
        assert memory.storage_shape == (2048,)
        # 3 B64 elements = 24 bytes; next iteration advances 512 bytes.
        assert memory.offsets == (f'2 * ((3) + AddImpl_repeat * 64) + {64 * i}',)
    for node in [a, b]:
        assert len(node.dst) == 2
        assert node.attrs['access_bytes'] == 512
    for node in [lo, hi]:
        assert node.attrs['arithmetic_form'] == ('u32' if dtype is DType.UINT64 else 's32')
        assert vf.values[node.dst[0]].dtype == ('uint32' if dtype is DType.UINT64 else 'int32')
