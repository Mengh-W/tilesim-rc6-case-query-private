# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Structure tests for dav_c310 Reg APIs directly used by Tensor APIs."""

import pytest

from core.backend.tile_op_costmodel.ascend_c_api import reg_api
from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value


def _value(name: str) -> Value:
    return Value(name, attrs={"reg_kind": "RegTensor"})


def test_supported_instruction_lowerers_keep_source_dependencies():
    dst, src0, src1, mask = map(_value, ("dst", "src0", "src1", "mask"))
    cases = [
        (reg_api.lower_reg_and(dst, src0, src1, mask, DType.FP32), VInst.VAND),
        (reg_api.lower_reg_select(dst, src0, src1, mask, DType.FP32), VInst.VSEL),
        (reg_api.lower_reg_reduce_sum(dst, src0, mask, DType.FP32), VInst.VCADD),
        (reg_api.lower_reg_reduce_max(dst, src0, mask, DType.FP32), VInst.VCMAX),
        (reg_api.lower_reg_reduce_min(dst, src0, mask, DType.FP32), VInst.VCMIN),
        (
            reg_api.lower_reg_reduce_max_with_data_block(dst, src0, mask, DType.FP32),
            VInst.VCGMAX,
        ),
    ]

    for node, expected in cases:
        assert node.inst is expected
        assert node.dst == [dst]
        assert node.src[-1] is mask


def test_unsupported_vfsimulator_leaves_remain_diagnostic_placeholders():
    dst, dst1, src0, src1, mask, scalar = map(
        _value, ("dst", "dst1", "src0", "src1", "mask", "scalar")
    )
    cases = [
        (reg_api.lower_reg_or(dst, src0, src1, mask, DType.INT32), "VOR"),
        (reg_api.lower_reg_not(dst, src0, mask, DType.INT32), "VNOT"),
        (reg_api.lower_reg_xor(dst, src0, src1, mask, DType.INT32), "VXOR"),
        (reg_api.lower_reg_arange(dst, scalar, DType.INT32), "VCI"),
        (reg_api.lower_reg_interleave(dst, dst1, src0, src1, DType.INT32), "VINTLV"),
        (reg_api.lower_reg_de_interleave(dst, dst1, src0, src1, DType.INT32), "VDINTLV"),
        (reg_api.lower_reg_mask_gen_with_reg_tensor(mask, src0, DType.INT32), "MOVVP"),
        (reg_api.lower_reg_mask_pack(dst, mask), "PPACK"),
        (reg_api.lower_reg_move_mask(mask, DType.FP16), "MOVP_B16"),
        (
            reg_api.lower_reg_un_pack(
                dst, src0, src_dtype=DType.INT8, dst_dtype=DType.INT16
            ),
            "VUNPACK",
        ),
        (reg_api.lower_reg_truncate(dst, src0, mask, DType.FP32), "VTRC"),
        (
            reg_api.lower_reg_reduce_sum_with_data_block(dst, src0, mask, DType.FP32),
            "VCGADD",
        ),
        (
            reg_api.lower_reg_reduce_min_with_data_block(dst, src0, mask, DType.FP32),
            "VCGMIN",
        ),
    ]

    for node, source_op in cases:
        assert node.inst is VInst.VPLACEHOLDER
        assert node.config["source_op"] == source_op
        assert node.config["source_api"].startswith("Reg::")
        assert node.config["reason"] == "instruction_not_supported_by_vfsimulator"


def test_cast_uses_supported_vfsimulator_variant_and_preserves_generic_vcvt():
    dst, src, mask = map(_value, ("dst", "src", "mask"))

    supported = reg_api.lower_reg_cast(
        dst, src, mask, DType.FP16, DType.FP32
    )
    generic = reg_api.lower_reg_cast(
        dst, src, mask, DType.INT16, DType.FP16, round_mode="CAST_RINT"
    )

    assert supported.inst is VInst.VCVT_F16_TO_F32
    assert supported.src == [src, mask]
    assert generic.inst is VInst.VPLACEHOLDER
    assert generic.config["source_op"] == "VCVT"
    assert generic.config["round_mode"] == "CAST_RINT"


def test_unaligned_load_and_store_preserve_address_and_state_values():
    memory, reg, unalign, addr = map(_value, ("memory", "reg", "unalign", "addr"))

    pre = reg_api.lower_reg_load_un_align_pre(
        unalign, memory, DType.FP32, addr_reg=addr
    )
    load = reg_api.lower_reg_load_un_align(
        reg, unalign, memory, DType.FP32, addr_reg=addr, address_increment=1
    )
    store = reg_api.lower_reg_store_un_align(
        memory, reg, unalign, DType.FP32, post_update_stride=1
    )
    post = reg_api.lower_reg_store_un_align_post(
        memory, unalign, DType.FP32, post_update_stride=0
    )

    assert pre.config["source_op"] == "VLDA"
    assert pre.dst == [unalign]
    assert load.config["source_op"] == "VLDU"
    assert load.dst == [reg, unalign, memory]
    assert store.config["source_op"] == "VSTUS"
    assert store.src[:3] == [memory, reg, unalign]
    assert post.config["source_op"] == "VSTAS"
    assert post.src == [memory, unalign]
    assert post.dst == [memory]  # VSTAS consumes UST; it does not redefine it.


def test_local_mem_bar_keeps_barrier_mode_and_explicit_dependency_token():
    before, after = _value("before"), _value("after")
    node = reg_api.lower_reg_local_mem_bar(
        "VEC_STORE", "SCALAR_LOAD", dependencies=[before], tokens=[after]
    )

    assert node.inst is VInst.VPLACEHOLDER
    assert node.src == [before]
    assert node.dst == [after]
    assert node.config["source_op"] == "MEM_BAR"
    assert node.config["barrier_mode"] == "VST_LD"
    assert node.config["reason"] == "barrier_instruction_not_supported_by_vfsimulator"


def test_create_mask_preserves_width_and_source_pattern():
    mask = _value("mask")

    node = reg_api.lower_reg_create_mask(mask, DType.INT16, pattern="VL1")

    assert node.inst is VInst.VPLACEHOLDER
    assert node.config["source_op"] == "PSET_B16"
    assert node.config["mask_pattern"] == "VL1"


@pytest.mark.parametrize(
    "name",
    [
        "lower_reg_and",
        "lower_reg_arange",
        "lower_reg_cast",
        "lower_reg_de_interleave",
        "lower_reg_interleave",
        "lower_reg_load_un_align",
        "lower_reg_load_un_align_pre",
        "lower_reg_local_mem_bar",
        "lower_reg_mask_gen_with_reg_tensor",
        "lower_reg_mask_pack",
        "lower_reg_move_mask",
        "lower_reg_not",
        "lower_reg_or",
        "lower_reg_reduce_max",
        "lower_reg_reduce_max_with_data_block",
        "lower_reg_reduce_min",
        "lower_reg_reduce_min_with_data_block",
        "lower_reg_reduce_sum",
        "lower_reg_reduce_sum_with_data_block",
        "lower_reg_select",
        "lower_reg_store_un_align",
        "lower_reg_store_un_align_post",
        "lower_reg_truncate",
        "lower_reg_un_pack",
        "lower_reg_xor",
    ],
)
def test_all_direct_reg_dependencies_are_exported(name: str):
    assert name in reg_api.__all__
    assert callable(getattr(reg_api, name))
