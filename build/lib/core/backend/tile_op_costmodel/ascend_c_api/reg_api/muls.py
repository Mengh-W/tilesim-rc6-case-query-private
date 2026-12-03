# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Muls`` for dav_c310 FP16/FP32."""

from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_masked_instruction,
)
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity


def lower_reg_muls(dst: VfValueEntity, src: VfValueEntity, scalar: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::Muls", VInst.VMULS, dst, [src, scalar], mask, dtype,
        supported={DType.INT16, DType.BF16, DType.INT32, DType.FP16, DType.FP32},
    )


__all__ = ["lower_reg_muls"]
