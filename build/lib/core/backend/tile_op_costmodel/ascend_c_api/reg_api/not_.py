# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the RegTensor overload of ``Reg::Not`` on dav_c310."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_not(dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    require_dtype("Reg::Not", dtype, _B8_B16_B32_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Not",
        "VNOT",
        src=[src, mask],
        dst=[dst],
        config={"operand_kind": "RegTensor", "mask_merge_mode": "ZEROING"},
    )


__all__ = ["lower_reg_not"]
