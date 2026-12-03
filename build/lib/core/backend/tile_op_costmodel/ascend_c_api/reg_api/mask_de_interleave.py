# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskDeInterleave`` predicate layout conversion."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_mask_de_interleave(
    dst0: VfValueEntity, dst1: VfValueEntity, src0: VfValueEntity, src1: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::MaskDeInterleave", dtype, _B8_B16_B32_DTYPES)
    return lower_placeholder_instruction(
        "Reg::MaskDeInterleave",
        f"PDINTLV_B{dtype.size * 8}",
        src=[src0, src1],
        dst=[dst0, dst1],
    )


__all__ = ["lower_reg_mask_de_interleave"]
