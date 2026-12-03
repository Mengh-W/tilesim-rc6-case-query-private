"""Native Rsqrt source lowering, strict timing and legacy semantic separation."""
import pytest
from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import DType, MemLoc, CoreUnit
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.frontend.dsl import T
from core.frontend.dsl.ast_to_mir import dsl_to_mir
from core.frontend.ir.mir.op_defs import get_op_def
from core.frontend.ir.mir.verifier import verify_module


def make(dtype=DType.FP32, size=129, target="910B1", **attrs):
    return TileOpEntity("rsqrt", TileOpCode.RSQRT,
        [TileEntity("src", dtype, MemLoc.UB, [size])],
        [TileEntity("dst", dtype, MemLoc.UB, [size])],
        TileOpContext(load_arc_config(target), 1, False, False), attrs=attrs)


@pytest.mark.parametrize("dtype", [DType.FP16, DType.FP32])
@pytest.mark.parametrize("count", [1, 63, 64, 127, 128, 129, 255, 256, 257, 1024])
def test_count_source_and_timing(dtype, count):
    op = make(dtype, count)
    lower = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    assert lower.cycles == lower.latency == 0 and not lower.unit_latency
    assert [i.inst for i in lower.cce_list] == [VInst.SET_MASK_COUNT, VInst.VMASK,
        VInst.VRSQRT, VInst.SET_MASK_NORM, VInst.VMASK]
    assert lower.cce_list[1].args["cce_args"] == [0, count]
    assert lower.cce_list[-1].args["cce_args"] == [-1, -1]
    assert all(not ({"name", "source", "row"} & i.args.keys()) for i in lower.cce_list)
    timed = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    assert timed.cycles > 0 and timed.unit_latency[CoreUnit.VEC] > 0
    assert [i.inst for i in timed.cce_list] == [i.inst for i in lower.cce_list]


@pytest.mark.parametrize("mask", [17, [0xff, 0]])
def test_mask_overload_keeps_repeats_and_strides(mask):
    op = make(size=512, overload="mask", mask=mask, repeat_time=3, src_repeat_stride=16)
    lower = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    assert [i.inst for i in lower.cce_list] == [VInst.VMASK, VInst.VRSQRT]
    assert lower.cce_list[-1].repeat == 3
    assert lower.cce_list[-1].args["srcRepeatStride"] == 16
    op.attrs["is_set_mask"] = False
    assert [i.inst for i in tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API).cce_list] == [VInst.VRSQRT]


@pytest.mark.parametrize("attrs", [{"overload": "unknown"}, {"overload": "mask", "mask": 65},
    {"overload": "mask", "repeat_time": 256}, {"count": 130}, {"count": 0}, {"src_block_stride": 2}])
def test_invalid_contract(attrs):
    with pytest.raises((ValueError, NotImplementedError)):
        tile_op_dispatch_cce(make(**attrs), TileOpType.ASCEND_C_API)


def test_unsupported_dtype_and_target_do_not_use_sqrt_proxy():
    with pytest.raises(NotImplementedError):
        tile_op_dispatch_cce(make(DType.BF16), TileOpType.ASCEND_C_API)
    with pytest.raises(KeyError):
        tile_op_dispatch(make(target="910B3"), TileOpType.ASCEND_C_API)


@T.prim_func
def rsqrt_dsl():
    with T.task("rsqrt", grid=(1,), core_type="AIV") as core:
        x = T.alloc.ub((129,), "float32")
        y = T.alloc.ub((129,), "float32")
        T.compute.rsqrt(x, dst=y, count=129, pipe_barrier_after=True)


def test_dsl_native_api_is_distinct_from_legacy_composite():
    module = dsl_to_mir(rsqrt_dsl)
    verify_module(module)
    op = module.funcs[0].body[0].body[-1]
    assert op.op == "ts.rsqrt"
    assert get_op_def(op.op).op_code is TileOpCode.RSQRT
    legacy = tile_op_dispatch(make(), TileOpType.ASCEND_C_API, version=0)
    assert [s["intrinsic"] for s in legacy.metadata["cce_steps"] if s["intrinsic"]] == ["VSQRT", "VECTOR_DUP", "VDIV"]
