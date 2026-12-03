# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-order tests for composite dav_c220 Ascend C API models."""

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import CoreType, CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B3")


def _context(arc, *, evaluate=True):
    return TileOpContext(arc, 1, False, False, evaluate_cce=evaluate)


@pytest.mark.parametrize(
    ("src_mem", "dst_mem", "inst", "unit"),
    [
        (MemLoc.GM, MemLoc.UB, VInst.COPY_GM_TO_UBUF, CoreUnit.AIV_MTE2),
        (MemLoc.UB, MemLoc.GM, VInst.COPY_UBUF_TO_GM, CoreUnit.AIV_MTE3),
    ],
)
def test_data_copy_uses_a2a3_memory_path(arc, src_mem, dst_mem, inst, unit):
    src = TileEntity("src", DType.FP16, src_mem, [8, 128])
    dst = TileEntity("dst", DType.FP16, dst_mem, [8, 128])
    op = TileOpEntity("copy", TileOpCode.DATA_COPY, [src], [dst], _context(arc), attrs={
        "overload": "params", "block_count": 8, "block_len": 8,
        "src_stride": 0, "dst_stride": 0,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert lowered.cycles == 0
    assert [item.inst for item in lowered.cce_list] == [inst]
    assert lowered.cce_list[0].args["bytes"] == 2048
    assert evaluated.cycles > 0
    assert set(evaluated.unit_latency) == {unit}


def test_data_copy_none_schema_attrs_use_shape_defaults(arc):
    src = TileEntity("src", DType.FP16, MemLoc.UB, [2, 128])
    dst = TileEntity("dst", DType.FP16, MemLoc.GM, [2, 128])
    op = TileOpEntity("copy_defaults", TileOpCode.DATA_COPY, [src], [dst], _context(arc), attrs={
        "overload": "params", "count": None, "block_count": None, "block_len": None,
        "src_stride": 0, "dst_stride": 0,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert result.cce_list[0].args["blockCount"] == 2
    assert result.cce_list[0].args["blockLen"] == 8


def test_data_copy_gm_to_l1_uses_aic_mte_path(arc):
    src = TileEntity("src", DType.FP16, MemLoc.GM, [8, 128])
    dst = TileEntity("dst", DType.FP16, MemLoc.L1, [8, 128])
    op = TileOpEntity("copy_l1", TileOpCode.DATA_COPY, [src], [dst], _context(arc), attrs={
        "overload": "params", "block_count": 8, "block_len": 8,
        "src_stride": 0, "dst_stride": 0,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [VInst.COPY_GM_TO_CBUF]
    assert set(evaluated.unit_latency) == {CoreUnit.AIC_MTE2}


@pytest.mark.parametrize(
    ("src_mem", "dst_mem", "inst"),
    [
        (MemLoc.GM, MemLoc.UB, VInst.COPY_GM_TO_UBUF_ALIGN_B16),
        (MemLoc.UB, MemLoc.GM, VInst.COPY_UBUF_TO_GM_ALIGN_B16),
    ],
)
def test_data_copy_pad_selects_dtype_width_intrinsic(arc, src_mem, dst_mem, inst):
    src = TileEntity("src", DType.FP16, src_mem, [4, 33])
    dst = TileEntity("dst", DType.FP16, dst_mem, [4, 40])
    op = TileOpEntity("pad", TileOpCode.DATA_COPY_PAD, [src], [dst], _context(arc), attrs={
        "overload": "params", "block_count": 4, "block_len": 66,
        "left_padding": 1, "right_padding": 2, "is_pad": True,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    expected = [VInst.SET_MOV_PAD_VAL, inst] if src_mem is MemLoc.GM else [inst]
    assert [item.inst for item in result.cce_list] == expected
    copy = result.cce_list[-1]
    assert copy.args["bytes"] == 264
    assert copy.args["leftPadding"] == 1


@pytest.mark.parametrize(
    ("opcode", "inst"),
    [
        (TileOpCode.REDUCE_SUM, VInst.VCADD),
        (TileOpCode.REDUCE_MAX, VInst.VCMAX),
        (TileOpCode.REDUCE_MIN, VInst.VCMIN),
    ],
)
def test_basic_reduce_preserves_mask_then_intrinsic_order(arc, opcode, inst):
    src = TileEntity("src", DType.FP16, MemLoc.UB, [8, 64])
    tmp = TileEntity("tmp", DType.FP16, MemLoc.UB, [8, 64])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [8])
    op = TileOpEntity("reduce", opcode, [src, tmp], [dst], _context(arc), attrs={
        "overload": "mask", "mask": 64, "repeat_time": 8, "src_repeat_stride": 8,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [VInst.VMASK, inst]
    assert lowered.cce_list[1].repeat == 8
    assert evaluated.cycles > 0


def test_reduce_sum_count_follows_accumulator_fence_sequence(arc):
    src = TileEntity("src", DType.FP32, MemLoc.UB, [64])
    tmp = TileEntity("tmp", DType.FP32, MemLoc.UB, [64])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [1])
    op = TileOpEntity("reduce_count", TileOpCode.REDUCE_SUM, [src, tmp], [dst], _context(arc), attrs={
        "overload": "count", "count": 64, "is_set_mask": True,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [
        VInst.SET_MASK_COUNT, VInst.VMASK, VInst.VCADD,
        VInst.SET_FLAG, VInst.WAIT_FLAG,
        VInst.GET_ACC_VAL, VInst.SCALAR_UB_STORE,
        VInst.SET_FLAG, VInst.WAIT_FLAG,
        VInst.SET_FLAG, VInst.WAIT_FLAG,
        VInst.SET_MASK_NORM, VInst.VMASK,
    ]


def test_reduce_sum_count_supports_more_than_one_vector_repeat(arc):
    src = TileEntity("src", DType.FP32, MemLoc.UB, [1024])
    tmp = TileEntity("tmp", DType.FP32, MemLoc.UB, [1024])
    dst = TileEntity("dst", DType.FP32, MemLoc.UB, [1])
    op = TileOpEntity("reduce_large_count", TileOpCode.REDUCE_SUM, [src, tmp], [dst], _context(arc), attrs={
        "overload": "count", "count": 1024, "is_set_mask": True,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list].count(VInst.VCADD) == 1


@pytest.mark.parametrize(
    ("opcode", "inst"),
    [
        (TileOpCode.REDUCE_MAX, VInst.VCMAX),
        (TileOpCode.REDUCE_MIN, VInst.VCMIN),
    ],
)
def test_reduce_maxmin_count_full_vector_keeps_scalar_handoffs(opcode, inst):
    arc = load_arc_config("910B1")
    src = TileEntity("src", DType.FP16, MemLoc.UB, [128])
    tmp = TileEntity("tmp", DType.FP16, MemLoc.UB, [128])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [1])
    op = TileOpEntity("reduce_count", opcode, [src, tmp], [dst], _context(arc), attrs={
        "overload": "count", "count": 128, "is_set_mask": True,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    instructions = [item.inst for item in lowered.cce_list]

    assert instructions.count(inst) == 1
    assert instructions.count(VInst.SET_FLAG) == 3
    assert instructions.count(VInst.WAIT_FLAG) == 3
    assert instructions.count(VInst.SCALAR_UB_LOAD) == 1
    assert instructions.count(VInst.SCALAR_UB_STORE) == 1
    # VCMAX/VCMIN -> V_S, scalar UB load/store and S_V readiness are priced
    # from their direct dependency ladders, not from a shared event surcharge.
    # Intrinsic readiness excludes the complete-call endpoint (2 cycles).
    assert evaluated.cycles == pytest.approx(86.0)
    assert CoreUnit.AIV_SCALAR in evaluated.unit_latency


@pytest.mark.parametrize(
    ("opcode", "inst"),
    [
        (TileOpCode.REDUCE_MAX, VInst.VCMAX),
        (TileOpCode.REDUCE_MIN, VInst.VCMIN),
    ],
)
def test_reduce_maxmin_count_tail_has_body_tail_and_final_stages(opcode, inst):
    arc = load_arc_config("910B1")
    src = TileEntity("src", DType.FP16, MemLoc.UB, [145])
    tmp = TileEntity("tmp", DType.FP16, MemLoc.UB, [145])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [1])
    op = TileOpEntity("reduce_count_tail", opcode, [src, tmp], [dst], _context(arc), attrs={
        "overload": "count", "count": 145, "is_set_mask": True,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    instructions = [item.inst for item in lowered.cce_list]

    assert instructions.count(inst) == 3
    assert instructions.count(VInst.SET_FLAG) == 12
    assert instructions.count(VInst.WAIT_FLAG) == 12
    # Each of the three ReduceImplNoIndex calls reads its result; the body and
    # tail values/indices add two loads apiece before the final merge.
    assert instructions.count(VInst.SCALAR_UB_LOAD) == 7
    assert instructions.count(VInst.SCALAR_UB_STORE) == 5
    # Three independently normalized readiness observations, without a final
    # complete-call observation in this context.
    assert evaluated.cycles == pytest.approx(338.0)
    assert CoreUnit.AIV_SCALAR in evaluated.unit_latency


def test_high_level_reduce_ra_and_large_ar_lower_to_expected_leaves(arc):
    src = TileEntity("src", DType.FP32, MemLoc.UB, [9, 256])
    tmp = TileEntity("tmp", DType.FP32, MemLoc.UB, [9, 256])
    dst_ra = TileEntity("dst_ra", DType.FP32, MemLoc.UB, [256])
    ra = TileOpEntity("reduce_ra", TileOpCode.REDUCE_MAX, [src, tmp], [dst_ra], _context(arc), attrs={
        "overload": "high_level", "pattern": "RA", "src_shape": [9, 256],
        "src_inner_pad": False, "is_reuse_source": False,
    })
    dst_ar = TileEntity("dst_ar", DType.FP32, MemLoc.UB, [9])
    ar = TileOpEntity("reduce_ar", TileOpCode.REDUCE_SUM, [src, tmp], [dst_ar], _context(arc), attrs={
        "overload": "high_level", "pattern": "AR", "src_shape": [9, 256],
        "src_inner_pad": False, "is_reuse_source": False,
    })

    ra_result = tile_op_dispatch_cce(ra, TileOpType.ASCEND_C_API)
    ar_result = tile_op_dispatch_cce(ar, TileOpType.ASCEND_C_API)

    assert VInst.VMAX in [item.inst for item in ra_result.cce_list]
    ar_insts = [item.inst for item in ar_result.cce_list]
    assert ar_insts.count(VInst.VADD) > 1
    assert ar_insts.count(VInst.VCGADD) > 1
    assert tile_op_dispatch(ar, TileOpType.ASCEND_C_API).cycles > 0


def test_sync_all_emits_source_control_sequence_without_fake_cycles(arc):
    op = TileOpEntity("sync", TileOpCode.SYNC_ALL, [], [], _context(arc), attrs={
        "is_aiv_only": True, "core_type": CoreType.AIV,
    })

    result = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [
        VInst.PIPE_BARRIER, VInst.FFTS_CROSS_CORE_SYNC, VInst.WAIT_FLAG_DEV,
    ]
    assert result.cycles == 0


def test_set_load_data_repeat_packs_dav_c220_config(arc):
    op = TileOpEntity("repeat", TileOpCode.SET_LOAD_DATA_REPEAT, [], [], _context(arc), attrs={
        "repeat_stride": 3, "repeat_time": 7, "repeat_mode": 1, "dst_stride": 5,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list] == [VInst.SET_L3D_RPT]
    assert result.cce_list[0].args["cce_args"] == [3 | (7 << 16) | (1 << 24)]
    assert result.cce_list[0].args["dst_stride"] == 5


def test_trans_data_to_5hd_requires_and_prices_sixteen_address_entries(arc):
    src = [TileEntity(f"src{i}", DType.FP16, MemLoc.UB, [16]) for i in range(16)]
    dst = [TileEntity(f"dst{i}", DType.FP16, MemLoc.UB, [16]) for i in range(16)]
    op = TileOpEntity("5hd", TileOpCode.TRANS_DATA_TO_5HD, src, dst, _context(arc), attrs={
        "repeat_times": 4, "src_rep_stride": 1, "dst_rep_stride": 1,
        "address_list_size": 16,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_VA_REG_SB, VInst.SET_VA_REG_SB,
        VInst.SET_VA_REG_SB, VInst.SET_VA_REG_SB, VInst.VTRANS,
    ]
    assert lowered.cce_list[-1].repeat == 4
    assert evaluated.cycles > 0
