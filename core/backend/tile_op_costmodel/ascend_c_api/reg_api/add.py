# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Add`` from dav_c310 ``kernel_reg_compute_vec_binary_impl.h``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp


def lower_reg_add(
    dst: Value,
    src0: Value,
    src1: Value,
    mask: Value,
    dtype: DType,
) -> VfInstOp:
    """Lower the ZEROING, RegTraitNumOne branch used by continuous Add."""

    if dtype not in {
        DType.UINT8,
        DType.INT8,
        DType.INT16,
        DType.BF16,
        DType.INT32,
        DType.FP16,
        DType.FP32,
    }:
        raise NotImplementedError(
            f"Reg::Add ZEROING RegTraitNumOne is not modeled for {dtype.name}"
        )
    return VfInstOp(
        VInst.VADD,
        src=[src0, src1, mask],
        dst=[dst],
        config={
            "source_api": "Reg::Add",
            "mask_merge_mode": "ZEROING",
            "reg_trait": "RegTraitNumOne",
        },
    )


__all__ = ["lower_reg_add"]
