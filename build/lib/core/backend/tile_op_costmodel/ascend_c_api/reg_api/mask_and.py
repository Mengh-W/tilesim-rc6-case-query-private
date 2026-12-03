# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskAnd`` to the dav_c310 ``pand`` leaf."""

from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction


def lower_reg_mask_and(dst: VfValueEntity, src0: VfValueEntity, src1: VfValueEntity, mask: VfValueEntity) -> VfInstEntity:
    return lower_placeholder_instruction(
        "Reg::MaskAnd", "PAND", src=[src0, src1, mask], dst=[dst]
    )


__all__ = ["lower_reg_mask_and"]
