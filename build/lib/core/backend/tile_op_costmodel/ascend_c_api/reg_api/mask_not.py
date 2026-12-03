# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskNot`` to the dav_c310 ``pnot`` leaf."""

from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction


def lower_reg_mask_not(dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity) -> VfInstEntity:
    return lower_placeholder_instruction(
        "Reg::MaskNot", "PNOT", src=[src, mask], dst=[dst]
    )


__all__ = ["lower_reg_mask_not"]
