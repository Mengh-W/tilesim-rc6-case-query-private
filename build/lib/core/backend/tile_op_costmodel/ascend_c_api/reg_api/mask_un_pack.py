# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskUnPack`` to the dav_c310 ``punpack`` leaf."""

from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction


def lower_reg_mask_un_pack(
    dst: VfValueEntity, src: VfValueEntity, *, part: str = "LOWEST"
) -> VfInstEntity:
    if part not in {"LOWEST", "HIGHEST"}:
        raise NotImplementedError(f"Reg::MaskUnPack part {part!r} is not modeled")
    return lower_placeholder_instruction(
        "Reg::MaskUnPack", "PUNPACK", src=[src], dst=[dst], config={"part": part}
    )


__all__ = ["lower_reg_mask_un_pack"]
