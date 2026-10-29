# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the RegTensor overload of ``Reg::Xor`` on dav_c310."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_xor(dst: Value, src0: Value, src1: Value, mask: Value, dtype: DType) -> VfInstOp:
    require_dtype("Reg::Xor", dtype, _B8_B16_B32_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Xor",
        "VXOR",
        src=[src0, src1, mask],
        dst=[dst],
        config={"operand_kind": "RegTensor", "mask_merge_mode": "ZEROING"},
    )


__all__ = ["lower_reg_xor"]
