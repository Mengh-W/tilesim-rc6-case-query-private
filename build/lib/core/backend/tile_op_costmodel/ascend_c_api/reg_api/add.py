# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Add`` from dav_c310 ``kernel_reg_compute_vec_binary_impl.h``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfValueEntity


def lower_reg_add(
    dst: VfValueEntity,
    src0: VfValueEntity,
    src1: VfValueEntity,
    mask: VfValueEntity,
    dtype: DType,
) -> VfInstEntity:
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
    return VfInstEntity(
        VInst.VADD.mnemonic,
        src=[src0.value_id, src1.value_id, mask.value_id],
        dst=[dst.value_id],
        attrs={
            "source_api": "Reg::Add",
            "mask_merge_mode": "ZEROING",
            "reg_trait": "RegTraitNumOne",
        },
    )


__all__ = ["lower_reg_add"]
