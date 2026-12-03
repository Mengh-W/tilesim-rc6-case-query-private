# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Source-order tests for high-level dav_c220 Ascend C APIs."""

import pytest

from core.arch.loader import load_arc_config
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpContext, TileOpEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.entity import CoreUnit, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@pytest.fixture(scope="module")
def arc():
    return load_arc_config("910B3")


def _context(arc):
    return TileOpContext(arc, 1, False, False)


def _unary_op(arc, opcode, *, count=256, dtype=DType.FP32, attrs=None, workspace=None):
    src = TileEntity("src", dtype, MemLoc.UB, [count])
    dst = TileEntity("dst", dtype, MemLoc.UB, [count])
    inputs = [src] + ([workspace] if workspace is not None else [])
    return TileOpEntity("high_level", opcode, inputs, [dst], _context(arc), attrs=attrs or {})


def test_exp_high_level_zero_taylor_delegates_to_basic_exp(arc):
    op = _unary_op(arc, TileOpCode.EXP, count=64, attrs={
        "taylor_expand_level": 0, "cal_count": 64, "tmp_buffer_mode": "framework",
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert lowered.cycles == lowered.latency == 0
    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_MASK_COUNT, VInst.VMASK, VInst.VEXP, VInst.SET_MASK_NORM, VInst.VMASK,
    ]
    assert evaluated.cycles > 0
    assert set(evaluated.unit_latency) == {CoreUnit.VEC}


def test_exp_high_level_taylor_path_matches_source_order(arc):
    op = _unary_op(arc, TileOpCode.EXP, attrs={
        "taylor_expand_level": 4,
        "cal_count": 256,
        "tmp_buffer_mode": "framework",
        "tmp_buffer_bytes": 3 * 256 * 4,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.VADDS,
        VInst.PIPE_BARRIER,
        VInst.VMASK,
        VInst.VCONV_F322F32F,
        VInst.PIPE_BARRIER,
        VInst.VSUB,
        VInst.PIPE_BARRIER,
        VInst.VEXP,
        VInst.PIPE_BARRIER,
        VInst.VMASK,
        VInst.VADDS,
        VInst.PIPE_BARRIER,
        VInst.VADDS,
        VInst.PIPE_BARRIER,
        VInst.VADDS,
        VInst.PIPE_BARRIER,
        VInst.VMUL,
        VInst.PIPE_BARRIER,
        VInst.VMULS,
        VInst.PIPE_BARRIER,
        VInst.VADD,
        VInst.PIPE_BARRIER,
        VInst.VMUL,
        VInst.PIPE_BARRIER,
        VInst.VMULS,
        VInst.PIPE_BARRIER,
        VInst.VADD,
        VInst.PIPE_BARRIER,
        VInst.VMUL,
        VInst.PIPE_BARRIER,
        VInst.VMULS,
        VInst.PIPE_BARRIER,
        VInst.VADD,
        VInst.PIPE_BARRIER,
        VInst.VMUL,
        VInst.PIPE_BARRIER,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]
    assert [item.args["scalar"] for item in lowered.cce_list if item.inst is VInst.VMULS] == [
        0.5,
        1.0 / 3,
        0.25,
    ]
    assert lowered.cycles == lowered.latency == 0
    assert evaluated.cycles > 0


def test_exp_high_level_explicit_workspace_controls_split_and_tail(arc):
    workspace = TileEntity("workspace", DType.UINT8, MemLoc.UB, [3 * 32 * 4])
    op = _unary_op(arc, TileOpCode.EXP, count=70, workspace=workspace, attrs={
        "taylor_expand_level": 2,
        "cal_count": 70,
        "tmp_buffer_mode": "explicit",
        "tmp_buffer_bytes": 3 * 32 * 4,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in result.cce_list].count(VInst.VCONV_F322F32F) == 3
    assert [item.args["cce_args"][1] for item in result.cce_list if item.inst is VInst.VMASK][:-1] == [
        32, 32, 32,
        32, 32, 32,
        6, 6, 6,
    ]


def test_exp_high_level_fp16_casts_each_workspace_chunk(arc):
    workspace = TileEntity("workspace", DType.UINT8, MemLoc.UB, [4 * 32 * 4])
    op = _unary_op(
        arc,
        TileOpCode.EXP,
        count=33,
        dtype=DType.FP16,
        workspace=workspace,
        attrs={
            "taylor_expand_level": 2,
            "cal_count": 33,
            "tmp_buffer_mode": "explicit",
            "tmp_buffer_bytes": 4 * 32 * 4,
        },
    )

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    insts = [item.inst for item in lowered.cce_list]
    assert insts.count(VInst.VCONV_F162F32) == 2
    assert insts.count(VInst.VCONV_F322F16) == 2
    assert evaluated.cycles > 0


def _select_op(
    arc,
    *,
    count=256,
    scalar_side="src1",
    src_last_axis=None,
    mask_last_axis=None,
    mask_dtype=DType.UINT8,
):
    src_last_axis = count if src_last_axis is None else src_last_axis
    mask_last_axis = src_last_axis if mask_last_axis is None else mask_last_axis
    src = TileEntity("src", DType.FP16, MemLoc.UB, [count])
    mask = TileEntity("mask", mask_dtype, MemLoc.UB, [mask_last_axis])
    workspace = TileEntity("workspace", DType.UINT8, MemLoc.UB, [1024])
    dst = TileEntity("dst", DType.FP16, MemLoc.UB, [count])
    return TileOpEntity(
        "select_l4",
        TileOpCode.SELECT_WITH_BYTES_MASK,
        [src, mask, workspace],
        [dst],
        _context(arc),
        attrs={
            "scalar": 0.0,
            "scalar_side": scalar_side,
            "first_axis": 1,
            "src_last_axis": src_last_axis,
            "mask_last_axis": mask_last_axis,
            "is_reuse_mask": True,
        },
    )


def test_select_with_bytes_mask_aligned_path_matches_source_order(arc):
    op = _select_op(arc)

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [
        VInst.PIPE_BARRIER,
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.VECTOR_DUP,
        VInst.PIPE_BARRIER,
        VInst.SET_CMP_MASK,
        VInst.PIPE_BARRIER,
        VInst.VMASK,
        VInst.VCONV_U82F16,
        VInst.PIPE_BARRIER,
        VInst.VCMPVS_EQ,
        VInst.PIPE_BARRIER,
        VInst.VSEL,
        VInst.PIPE_BARRIER,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]
    select_inst = next(item for item in lowered.cce_list if item.inst is VInst.VSEL)
    assert select_inst.args["selMode"] == "VSEL_TENSOR_SCALAR_MODE"
    assert lowered.cycles == lowered.latency == 0
    assert evaluated.cycles > 0


def test_select_with_bytes_mask_reverse_and_workspace_loop(arc):
    op = _select_op(arc, count=512, scalar_side="src0")

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    insts = [item.inst for item in result.cce_list]
    assert insts.count(VInst.VCONV_U82F16) == 2
    assert insts.count(VInst.VCMP_NE) == 2
    assert insts.count(VInst.VSEL) == 2


@pytest.mark.parametrize(
    ("mask_dtype", "cast_inst"),
    [
        (DType.INT16, VInst.VCONV_S162F16),
        (DType.INT32, VInst.VCONV_F322F16O),
    ],
)
def test_select_with_bytes_mask_reinterprets_supported_mask_widths(arc, mask_dtype, cast_inst):
    op = _select_op(arc, mask_dtype=mask_dtype)

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert cast_inst in [item.inst for item in lowered.cce_list]
    assert evaluated.cycles > 0


def test_select_with_bytes_mask_non_aligned_requires_gather_mask_model(arc):
    op = _select_op(arc, count=256, mask_last_axis=512)

    with pytest.raises(NotImplementedError, match="GatherMask"):
        tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)


def test_sigmoid_framework_mode_matches_dav_c220_intrinsic_order(arc):
    op = _unary_op(arc, TileOpCode.SIGMOID, count=128, attrs={
        "cal_count": 128, "tmp_buffer_mode": "framework", "tmp_buffer_bytes": 512,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert lowered.cycles == lowered.latency == 0
    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.PIPE_BARRIER,
        VInst.VMULS,
        VInst.PIPE_BARRIER,
        VInst.VEXP,
        VInst.PIPE_BARRIER,
        VInst.VADDS,
        VInst.VECTOR_DUP,
        VInst.PIPE_BARRIER,
        VInst.VDIV,
        VInst.PIPE_BARRIER,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]
    assert lowered.cce_list[7].source_api_call_start  # Adds
    assert lowered.cce_list[8].source_api_call_start  # Duplicate
    assert evaluated.cycles > 0


def test_sigmoid_explicit_workspace_controls_split_and_tail(arc):
    workspace = TileEntity("workspace", DType.FP32, MemLoc.UB, [32])
    op = _unary_op(arc, TileOpCode.SIGMOID, count=70, workspace=workspace, attrs={
        "cal_count": 70, "tmp_buffer_mode": "explicit", "tmp_buffer_bytes": None,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    insts = [item.inst for item in result.cce_list]
    assert insts.count(VInst.VMASK) == 3  # split mask, tail mask, ResetMask
    assert insts.count(VInst.VMULS) == 3
    assert insts.count(VInst.VEXP) == 3
    assert insts.count(VInst.VDIV) == 3


def test_swish_matches_dav_c220_count_mode_sequence(arc):
    op = _unary_op(arc, TileOpCode.SWISH, count=96, attrs={
        "data_size": 96, "scalar_value": 1.5, "is_reuse_source": False,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)

    assert [item.inst for item in lowered.cce_list] == [
        VInst.SET_MASK_COUNT,
        VInst.VMASK,
        VInst.VMULS,
        VInst.PIPE_BARRIER,
        VInst.VEXP,
        VInst.PIPE_BARRIER,
        VInst.VADDS,
        VInst.PIPE_BARRIER,
        VInst.VDIV,
        VInst.PIPE_BARRIER,
        VInst.SET_MASK_NORM,
        VInst.VMASK,
    ]
    assert lowered.cce_list[2].args["scalar"] == -1.5
    assert evaluated.cycles > 0


def test_tanh_matches_cann9_dav_c220_formula_and_workspace_path(arc):
    op = _unary_op(arc, TileOpCode.TANH, count=64, attrs={
        "cal_count": 64, "tmp_buffer_bytes": 65536,
    })

    lowered = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)
    evaluated = tile_op_dispatch(op, TileOpType.ASCEND_C_API)
    insts = [item.inst for item in lowered.cce_list]

    assert insts[:3] == [VInst.SET_MASK_COUNT, VInst.VMASK, VInst.VMASK]
    assert [inst for inst in insts if inst not in {
        VInst.SET_MASK_COUNT, VInst.VMASK, VInst.SET_MASK_NORM, VInst.PIPE_BARRIER,
    }] == [
        VInst.VMINS,
        VInst.VMAXS,
        VInst.VMULS,
        VInst.VEXP,
        VInst.VADDS,
        VInst.VADDS,
        VInst.VDIV,
    ]
    assert insts.count(VInst.PIPE_BARRIER) == 7
    assert lowered.cycles == lowered.latency == 0
    assert evaluated.cycles > 0


def test_high_level_cce_args_do_not_contain_debug_fields(arc):
    op = _unary_op(arc, TileOpCode.SWISH, count=32, attrs={
        "data_size": 32, "scalar_value": 1.0,
    })

    result = tile_op_dispatch_cce(op, TileOpType.ASCEND_C_API)

    assert all(not ({"name", "source", "row"} & set(item.args)) for item in result.cce_list)
