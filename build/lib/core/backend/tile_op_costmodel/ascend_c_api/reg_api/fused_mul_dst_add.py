# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::FusedMulDstAdd`` to the dav_c310 ``vmadd`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.BF16, DType.FP32}


def lower_reg_fused_mul_dst_add(
    dst: VfValueEntity, src0: VfValueEntity, src1: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::FusedMulDstAdd", dtype, _SUPPORTED_DTYPES)
    return lower_placeholder_instruction(
        "Reg::FusedMulDstAdd",
        "VMADD",
        src=[dst, src0, src1, mask],
        dst=[dst],
        config={"mask_merge_mode": "MERGING"},
    )


__all__ = ["lower_reg_fused_mul_dst_add"]
