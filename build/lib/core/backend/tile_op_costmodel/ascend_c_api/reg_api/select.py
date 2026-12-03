# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the RegTensor overload of ``Reg::Select`` on dav_c310."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_DTYPES, lower_masked_instruction


def lower_reg_select(dst: VfValueEntity, src0: VfValueEntity, src1: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::Select", VInst.VSEL, dst, [src0, src1], mask, dtype, supported=_B8_B16_B32_DTYPES
    )


__all__ = ["lower_reg_select"]
