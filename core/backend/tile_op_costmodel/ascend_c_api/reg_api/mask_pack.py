# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskPack`` to the dav_c310 ``ppack`` leaf."""

from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction


def lower_reg_mask_pack(dst: Value, src: Value, *, part: str = "LOWEST") -> VfInstOp:
    if part not in {"LOWEST", "HIGHEST"}:
        raise NotImplementedError(f"Reg::MaskPack part {part!r} is not modeled")
    return lower_placeholder_instruction(
        "Reg::MaskPack", "PPACK", src=[src], dst=[dst], config={"part": part}
    )


__all__ = ["lower_reg_mask_pack"]
