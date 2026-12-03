# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the intrinsic ``Reg::Sqrt`` branch for dav_c310."""

from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_masked_instruction,
)
from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity


def lower_reg_sqrt(dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::Sqrt", VInst.VSQRT, dst, [src], mask, dtype, supported={DType.FP16, DType.FP32},
        vfsimulator_supported=False,
    )


__all__ = ["lower_reg_sqrt"]
