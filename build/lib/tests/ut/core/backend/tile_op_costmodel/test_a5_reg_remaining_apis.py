# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Structure tests for the remaining public dav_c310 Reg APIs."""

import pytest

from core.backend.tile_op_costmodel.ascend_c_api import reg_api
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfStorageKind, VfValueEntity


_LOWERERS = [
    "lower_reg_axpy",
    "lower_reg_compare",
    "lower_reg_compare_scalar",
    "lower_reg_copy",
    "lower_reg_data_copy",
    "lower_reg_data_copy_un_align",
    "lower_reg_data_copy_un_align_post",
    "lower_reg_data_copy_un_align_pre",
    "lower_reg_fused_exp_sub",
    "lower_reg_fused_mul_dst_add",
    "lower_reg_gather",
    "lower_reg_gather_mask",
    "lower_reg_log",
    "lower_reg_log10",
    "lower_reg_mask_and",
    "lower_reg_mask_de_interleave",
    "lower_reg_mask_interleave",
    "lower_reg_mask_not",
    "lower_reg_mask_or",
    "lower_reg_mask_un_pack",
    "lower_reg_mask_xor",
    "lower_reg_maxs",
    "lower_reg_mins",
    "lower_reg_mul_add_dst",
    "lower_reg_neg",
    "lower_reg_pack",
    "lower_reg_pair_reduce_sum",
    "lower_reg_scatter",
    "lower_reg_shift_left",
    "lower_reg_shift_lefts",
    "lower_reg_shift_right",
    "lower_reg_shift_rights",
]


def _value(name: str) -> VfValueEntity:
    return VfValueEntity(name, VfStorageKind.REGISTER, "fp32")


@pytest.mark.parametrize("name", _LOWERERS)
def test_remaining_reg_lowerers_are_exported(name: str):
    assert name in reg_api.__all__
    assert callable(getattr(reg_api, name))


def test_supported_leaves_use_real_vf_instructions():
    dst, src0, src1, scalar, mask, memory = map(
        _value, ("dst", "src0", "src1", "scalar", "mask", "memory")
    )
    cases = [
        (reg_api.lower_reg_compare(dst, src0, src1, mask, DType.FP32, mode="LT"), VInst.VCMP_LT),
        (
            reg_api.lower_reg_compare_scalar(
                dst, src0, scalar, mask, DType.FP32, mode="EQ"
            ),
            VInst.VCMPVS_EQ,
        ),
        (reg_api.lower_reg_log(dst, src0, mask, DType.FP32), VInst.VLN),
        (reg_api.lower_reg_maxs(dst, src0, scalar, mask, DType.FP32), VInst.VMAXS),
        (reg_api.lower_reg_mins(dst, src0, scalar, mask, DType.FP32), VInst.VMINS),
        (
            reg_api.lower_reg_data_copy(
                dst, memory, DType.FP32, direction="load", post_update_stride=1
            ),
            VInst.VLDS,
        ),
        (
            reg_api.lower_reg_data_copy(
                memory,
                src0,
                DType.FP32,
                direction="store",
                mask=mask,
                post_update_stride=1,
            ),
            VInst.VSTS,
        ),
        (
            reg_api.lower_reg_shift_lefts(dst, src0, scalar, mask, DType.INT32),
            VInst.VSHLS,
        ),
        (
            reg_api.lower_reg_shift_rights(dst, src0, scalar, mask, DType.INT32),
            VInst.VSHRS,
        ),
    ]

    for node, expected in cases:
        assert node.name == expected.mnemonic
        assert node.attrs["source_api"].startswith("Reg::")


def test_unsupported_source_leaves_preserve_operation_and_dependencies():
    dst, dst1, src0, src1, scalar, mask, memory, state, index = map(
        _value,
        ("dst", "dst1", "src0", "src1", "scalar", "mask", "memory", "state", "index"),
    )
    cases = [
        (reg_api.lower_reg_axpy(dst, src0, scalar, mask, DType.FP32), "VAXPY"),
        (reg_api.lower_reg_copy(dst, src0, DType.FP32), "VMOV"),
        (reg_api.lower_reg_data_copy(dst, memory, DType.FP32, direction="load"), "VLD"),
        (
            reg_api.lower_reg_fused_exp_sub(dst, src0, src1, mask, DType.FP32),
            "VEXPDIF",
        ),
        (
            reg_api.lower_reg_fused_mul_dst_add(dst, src0, src1, mask, DType.FP32),
            "VMADD",
        ),
        (
            reg_api.lower_reg_gather(dst, memory, index, DType.FP32, mask=mask),
            "VGATHER2",
        ),
        (reg_api.lower_reg_gather_mask(dst, src0, mask, DType.FP32), "VSQZ"),
        (reg_api.lower_reg_log10(dst, src0, mask, DType.FP32), "LOG10_IMPL"),
        (reg_api.lower_reg_mask_and(dst, src0, src1, mask), "PAND"),
        (reg_api.lower_reg_mask_not(dst, src0, mask), "PNOT"),
        (reg_api.lower_reg_mask_or(dst, src0, src1, mask), "POR"),
        (reg_api.lower_reg_mask_xor(dst, src0, src1, mask), "PXOR"),
        (reg_api.lower_reg_neg(dst, src0, mask, DType.FP32), "VNEG"),
        (reg_api.lower_reg_pair_reduce_sum(dst, src0, mask, DType.FP32), "VCPADD"),
        (reg_api.lower_reg_scatter(memory, src0, index, mask, DType.FP32), "VSCATTER"),
        (reg_api.lower_reg_shift_left(dst, src0, src1, mask, DType.INT32), "VSHL"),
        (reg_api.lower_reg_shift_right(dst, src0, src1, mask, DType.INT32), "VSHR"),
        (
            reg_api.lower_reg_data_copy_un_align(
                memory, dst, state, DType.FP32, direction="load"
            ),
            "VLDU",
        ),
        (
            reg_api.lower_reg_data_copy_un_align_pre(state, memory, DType.FP32),
            "VLDAS",
        ),
        (
            reg_api.lower_reg_data_copy_un_align_post(memory, state, DType.FP32),
            "VSTAR",
        ),
    ]

    for node, source_op in cases:
        assert node.name == VInst.VPLACEHOLDER.mnemonic
        assert node.attrs["source_op"] == source_op
        assert node.src or node.dst

    assert cases[0][0].src == [dst.value_id, src0.value_id, scalar.value_id, mask.value_id]


def test_mask_layout_and_pack_overloads_keep_all_outputs_and_config():
    dst0, dst1, src0, src1 = map(_value, ("dst0", "dst1", "src0", "src1"))

    interleave = reg_api.lower_reg_mask_interleave(
        dst0, dst1, src0, src1, DType.FP16
    )
    de_interleave = reg_api.lower_reg_mask_de_interleave(
        dst0, dst1, src0, src1, DType.FP16
    )
    unpack = reg_api.lower_reg_mask_un_pack(dst0, src0, part="HIGHEST")
    pack = reg_api.lower_reg_pack(
        dst0,
        src0,
        src_dtype=DType.INT32,
        dst_dtype=DType.INT16,
        part="LOWEST",
    )

    assert interleave.dst == de_interleave.dst == [dst0.value_id, dst1.value_id]
    assert interleave.attrs["source_op"] == "PINTLV_B16"
    assert de_interleave.attrs["source_op"] == "PDINTLV_B16"
    assert unpack.attrs["part"] == "HIGHEST"
    assert pack.attrs["source_op"] == "VPACK"


def test_unsupported_branches_fail_explicitly():
    dst, src0, src1, mask = map(_value, ("dst", "src0", "src1", "mask"))

    with pytest.raises(NotImplementedError, match="compound sequence"):
        reg_api.lower_reg_log(dst, src0, mask, DType.FP32, algo="PRECISION_1ULP")
    with pytest.raises(NotImplementedError, match="FP16<-FP32"):
        reg_api.lower_reg_fused_exp_sub(
            dst,
            src0,
            src1,
            mask,
            DType.FP16,
            src_dtype=DType.FP32,
        )
