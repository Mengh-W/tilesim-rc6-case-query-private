from types import SimpleNamespace as NS
import pytest
from core.backend.tile_op_costmodel.plain_ops.l1_fill import l1_fill
from core.common.entity import DType, MemLoc, CoreUnit
from tests.ut.core.frontend.adaptor.hivm.test_review_final_semantics import builder
from core.common.tile_op_enum import TileOpCode


def test_hivm_scalar_l1_broadcast_is_write_only_aic_fill():
    b=builder()
    op=b._parse_hivm_instruction('hivm.hir.vbrc ins(%cst : bf16) outs(%dst : memref<8192xbf16, #hivm.address_space<cbuf>>)')
    assert op.op_code == TileOpCode.L1_FILL
    assert not op.inputs


def test_l1_fill_uses_measured_size_and_no_gm_traffic():
    op=NS(i_operand=[],o_operand=[NS(buffer_type=MemLoc.L1,data_type_str=DType.FP16,shape=[8192])],context=NS(arc_config=NS(clock_freq=1650)))
    result=l1_fill(NS(tile_op=op))
    assert result.latency == pytest.approx(0.05042109995039683)
    assert result.unit_latency == {CoreUnit.AIC_MTE2:result.latency}
    assert result.data_transfer == {}
    assert result.metadata['l1_write_bytes']==16384
    op.o_operand[0].shape=[65536]
    with pytest.raises(ValueError,match='measured'):
        l1_fill(NS(tile_op=op))


def test_l1_fill_registry_does_not_claim_accuracy_validated_model():
    from core.arch import ArchName
    from core.backend.tile_op_costmodel.tile_op_registry import GLOBAL_TILEOP_REGISTRY
    from core.backend.tile_op_costmodel.entity import TileOpModelStatus
    item=GLOBAL_TILEOP_REGISTRY.get(TileOpCode.L1_FILL, 'plain', arch=ArchName.N950PR_9579)
    assert item.status is TileOpModelStatus.APPROXIMATION
    assert 'isolated' in item.status_reason


@pytest.mark.parametrize('shape', [[-2, -4], [0, -4], [1.5], [True]])
def test_l1_fill_rejects_invalid_dimensions_before_multiplication(shape):
    op = NS(i_operand=[], o_operand=[NS(buffer_type=MemLoc.L1,
            data_type_str=DType.FP16, shape=shape)])
    with pytest.raises(ValueError, match='nonnegative integers'):
        l1_fill(NS(tile_op=op))


def test_l1_fill_zero_extent_has_no_work():
    op = NS(i_operand=[], o_operand=[NS(buffer_type=MemLoc.L1,
            data_type_str=DType.BF16, shape=[0, 8192])])
    result = l1_fill(NS(tile_op=op))
    assert result.latency == 0
    assert result.data_transfer == {}
