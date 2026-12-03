# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Adds`` for dav_c310 FP16/FP32."""

from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_masked_instruction,
)
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity


def lower_reg_adds(dst: VfValueEntity, src: VfValueEntity, scalar: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::Adds", VInst.VADDS, dst, [src, scalar], mask, dtype,
        supported={
            DType.UINT8,
            DType.INT8,
            DType.INT16,
            DType.BF16,
            DType.INT32,
            DType.FP16,
            DType.FP32,
        },
    )


__all__ = ["lower_reg_adds"]
