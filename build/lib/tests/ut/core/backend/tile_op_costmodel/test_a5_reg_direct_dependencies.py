# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Structure tests for dav_c310 Reg APIs directly used by Tensor APIs."""

import ast
from pathlib import Path

import pytest

from core.backend.tile_op_costmodel.ascend_c_api import reg_api
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfStorageKind, VfValueEntity


def _value(name: str) -> VfValueEntity:
    return VfValueEntity(name, VfStorageKind.REGISTER, "fp32")


def test_ascend_c_api_models_do_not_import_frontend():
    violations = []
    for path in Path(reg_api.__file__).parent.parent.rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_bytes())):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom) else
                       [alias.name for alias in node.names] if isinstance(node, ast.Import) else [])
            if any(module == "core.frontend" or module.startswith("core.frontend.") for module in modules):
                violations.append(f"{path.name}:{node.lineno}")
    assert violations == []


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
        assert node.name == expected.mnemonic
        assert node.dst == [dst.value_id]
        assert node.src[-1] == mask.value_id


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
        assert node.name == VInst.VPLACEHOLDER.mnemonic
        assert node.attrs["source_op"] == source_op
        assert node.attrs["source_api"].startswith("Reg::")
        assert node.attrs["reason"] == "instruction_not_supported_by_vfsimulator"


def test_cast_uses_supported_vfsimulator_variant_and_preserves_generic_vcvt():
    dst, src, mask = map(_value, ("dst", "src", "mask"))

    supported = reg_api.lower_reg_cast(
        dst, src, mask, DType.FP16, DType.FP32
    )
    generic = reg_api.lower_reg_cast(
        dst, src, mask, DType.INT16, DType.FP16, round_mode="CAST_RINT"
    )

    assert supported.name == VInst.VCVT_F16_TO_F32.mnemonic
    assert supported.src == [src.value_id, mask.value_id]
    assert generic.name == VInst.VPLACEHOLDER.mnemonic
    assert generic.attrs["source_op"] == "VCVT"
    assert generic.attrs["round_mode"] == "CAST_RINT"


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

    assert pre.attrs["source_op"] == "VLDA"
    assert pre.dst == [unalign.value_id]
    assert load.attrs["source_op"] == "VLDU"
    assert load.dst == [reg.value_id, unalign.value_id, memory.value_id]
    assert store.attrs["source_op"] == "VSTUS"
    assert store.src[:3] == [memory.value_id, reg.value_id, unalign.value_id]
    assert post.attrs["source_op"] == "VSTAS"
    assert post.src == [memory.value_id, unalign.value_id]
    assert post.dst == [memory.value_id]  # VSTAS consumes UST; it does not redefine it.


def test_local_mem_bar_keeps_barrier_mode_and_explicit_dependency_token():
    before, after = _value("before"), _value("after")
    node = reg_api.lower_reg_local_mem_bar(
        "VEC_STORE", "SCALAR_LOAD", dependencies=[before], tokens=[after]
    )

    assert node.name == VInst.VPLACEHOLDER.mnemonic
    assert node.src == [before.value_id]
    assert node.dst == [after.value_id]
    assert node.attrs["source_op"] == "MEM_BAR"
    assert node.attrs["barrier_mode"] == "VST_LD"
    assert node.attrs["reason"] == "barrier_instruction_not_supported_by_vfsimulator"


def test_create_mask_preserves_width_and_source_pattern():
    mask = _value("mask")

    node = reg_api.lower_reg_create_mask(mask, DType.INT16, pattern="VL1")

    assert node.name == VInst.VPLACEHOLDER.mnemonic
    assert node.attrs["source_op"] == "PSET_B16"
    assert node.attrs["mask_pattern"] == "VL1"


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
