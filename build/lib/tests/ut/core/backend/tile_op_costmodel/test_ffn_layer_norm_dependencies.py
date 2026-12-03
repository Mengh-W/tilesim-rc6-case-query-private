"""Source-chain and calibrated scalar contracts for the A2 validation kernels."""
from collections import Counter
import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode as Op, TileOpType
from core.common.vinst import VInst


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B1")


def gelu(arc, count=129, high_precision=False, high_performance=False):
    # 128 elements fit each scratch chunk in both precision modes.
    src = TileEntity("x", DType.FP16, MemLoc.UB, [count])
    dst = TileEntity("y", DType.FP16, MemLoc.UB, [count])
    tmp = TileEntity("tmp", DType.UINT8, MemLoc.UB, [1536 if high_precision else 512])
    return TileOpEntity("gelu", Op.GELU, [src, tmp], [dst], TileOpContext(arc, 1, False, False),
                        attrs=dict(data_size=count, high_precision=high_precision, high_performance=high_performance))


@pytest.mark.parametrize("high_precision", [False, True])
def test_gelu_chunk_tail_and_api_lowering(arc, high_precision):
    high_performance = False
    op = gelu(arc, high_precision=high_precision, high_performance=high_performance)
    lower = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    assert lower.cycles == lower.latency == 0 and not lower.unit_latency
    assert result.cycles > 0 and result.latency > 0
    c = Counter(i.inst for i in lower.cce_list)
    assert c[VInst.VEXP] == 4
    assert c[VInst.VDIV] == (0 if high_performance else 2)
    assert c[VInst.VCONV_F162F32] == c[VInst.VCONV_F322F16] == (2 if high_precision else 0)
    assert c[VInst.PIPE_BARRIER] == 2 * (13 + int(high_performance) + 2 * int(high_precision))
    masks = [i.args["cce_args"] for i in lower.cce_list if i.inst is VInst.VMASK]
    assert masks[:2] == [[0, 128], [0, 1]]
    arithmetic = [i.inst for i in lower.cce_list if i.inst.name.startswith("V") and i.inst is not VInst.VMASK]
    start = int(high_precision)
    assert arithmetic[start:start + 7] == [VInst.VMUL, VInst.VMUL, VInst.VMULS, VInst.VADD, VInst.VMULS, VInst.VMINS, VInst.VEXP]


def test_gelu_bad_scratch_and_count_fail(arc):
    with pytest.raises(NotImplementedError, match="Reciprocal"):
        tile_op_dispatch_cce(gelu(arc, high_performance=True), TileOpType.ASCEND_C_API)
    op = gelu(arc)
    op.i_operand[1].shape = [16]
    with pytest.raises(ValueError, match="workspace"):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    op = gelu(arc)
    op.attrs["data_size"] = 130
    with pytest.raises(ValueError, match="capacity"):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


@pytest.mark.parametrize("operation,cycles", [("neg", 1), ("add", 4), ("sqrt", 19), ("reciprocal", 13)])
def test_scalar_fp32_math_is_not_vector_math(arc, operation, cycles):
    src = TileEntity("s", DType.FP32, MemLoc.REG, [1])
    dst = TileEntity("d", DType.FP32, MemLoc.REG, [1])
    op = TileOpEntity("scalar", Op.SCALAR_AIV, [src], [dst], TileOpContext(arc, 1, False, False), attrs={"operation": operation})
    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    assert lowered.cycles == 0
    assert result.cycles == cycles
    assert len(result.cce_list) == 1
    assert result.cce_list[0].inst.component.desc == "aiv_scalar"


def test_caller_pipe_barrier_keeps_producer_timing(arc):
    src = TileEntity("x", DType.FP32, MemLoc.UB, [1024])
    dst = TileEntity("y", DType.FP32, MemLoc.UB, [1024])
    op = TileOpEntity("muls", Op.MULS, [src], [dst], TileOpContext(arc, 1, False, False), attrs={"scalar": 0.5})
    issued = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    op.attrs["pipe_barrier_after"] = True
    completed = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    assert completed.cycles > issued.cycles + 16
    assert lowered.cce_list[-1].inst is VInst.PIPE_BARRIER


@pytest.mark.parametrize("mode,expected", [("LEFT", VInst.SET_FMATRIX), ("RIGHT", VInst.SET_FMATRIX_B)])
def test_a2_load3d_fmatrix_source_branches(arc, mode, expected):
    src = TileEntity("l1", DType.FP16, MemLoc.L1, [128, 64])
    dst = TileEntity("l0", DType.FP16, MemLoc.L0A, [128, 64])
    op = TileOpEntity("load3d", Op.LOAD_DATA, [src], [dst], TileOpContext(arc, 1, False, False), attrs={
        "overload": "3d_v2", "is_set_fmatrix": True, "fmatrix_mode": mode,
        "l1_h": 1, "l1_w": 128, "pad_list": [0, 0, 0, 0],
        "params": {"mExtension": 128, "kExtension": 64},
    })
    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    assert [i.inst for i in result.cce_list] == [expected, VInst.LOAD3D]
    assert result.data_transfer[(MemLoc.L1, MemLoc.L0A)] == 128 * 64 * 2
