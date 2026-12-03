# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::FusedExpSub`` to the dav_c310 ``vexpdif`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_PAIRS = {
    "5102": {(DType.FP16, DType.FP16), (DType.FP32, DType.FP32)},
    "other": {(DType.FP32, DType.FP32), (DType.FP32, DType.FP16)},
}


def lower_reg_fused_exp_sub(
    dst: VfValueEntity,
    src0: VfValueEntity,
    src1: VfValueEntity,
    mask: VfValueEntity,
    dst_dtype: DType,
    *,
    src_dtype: DType | None = None,
    layout: str = "ONE",
    arch_variant: str = "5102",
) -> VfInstEntity:
    src_dtype = dst_dtype if src_dtype is None else src_dtype
    require_dtype("Reg::FusedExpSub", dst_dtype, {DType.FP16, DType.FP32})
    require_dtype("Reg::FusedExpSub", src_dtype, {DType.FP16, DType.FP32})
    if arch_variant not in _SUPPORTED_PAIRS:
        raise NotImplementedError(f"Reg::FusedExpSub arch variant {arch_variant!r} is not modeled")
    if (dst_dtype, src_dtype) not in _SUPPORTED_PAIRS[arch_variant]:
        raise NotImplementedError(
            f"Reg::FusedExpSub is not modeled for {dst_dtype.name}<-{src_dtype.name} on {arch_variant}"
        )
    if layout not in {"ZERO", "ONE"}:
        raise NotImplementedError(f"Reg::FusedExpSub layout {layout!r} is not modeled")
    return lower_placeholder_instruction(
        "Reg::FusedExpSub",
        "VEXPDIF",
        src=[src0, src1, mask],
        dst=[dst],
        config={
            "layout": layout,
            "mask_merge_mode": "ZEROING",
            "dst_dtype": dst_dtype.name,
            "src_dtype": src_dtype.name,
            "arch_variant": arch_variant,
        },
    )


__all__ = ["lower_reg_fused_exp_sub"]
