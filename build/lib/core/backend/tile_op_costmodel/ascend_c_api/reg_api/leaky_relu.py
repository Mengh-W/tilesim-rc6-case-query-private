# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the single-register ``Reg::LeakyRelu`` form from dav_c310."""

from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_masked_instruction,
)
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity


def lower_reg_leaky_relu(
    dst: VfValueEntity, src: VfValueEntity, scalar: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::LeakyRelu",
        VInst.VLRELU,
        dst,
        [src, scalar],
        mask,
        dtype,
        supported={DType.FP16, DType.FP32},
    )


__all__ = ["lower_reg_leaky_relu"]
