# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskOr`` to the dav_c310 ``por`` leaf."""

from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction


def lower_reg_mask_or(dst: Value, src0: Value, src1: Value, mask: Value) -> VfInstOp:
    return lower_placeholder_instruction(
        "Reg::MaskOr", "POR", src=[src0, src1, mask], dst=[dst]
    )


__all__ = ["lower_reg_mask_or"]
