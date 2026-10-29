# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskNot`` to the dav_c310 ``pnot`` leaf."""

from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction


def lower_reg_mask_not(dst: Value, src: Value, mask: Value) -> VfInstOp:
    return lower_placeholder_instruction(
        "Reg::MaskNot", "PNOT", src=[src, mask], dst=[dst]
    )


__all__ = ["lower_reg_mask_not"]
