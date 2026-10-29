# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the RegTensor overload of ``Reg::Not`` on dav_c310."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_not(dst: Value, src: Value, mask: Value, dtype: DType) -> VfInstOp:
    require_dtype("Reg::Not", dtype, _B8_B16_B32_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Not",
        "VNOT",
        src=[src, mask],
        dst=[dst],
        config={"operand_kind": "RegTensor", "mask_merge_mode": "ZEROING"},
    )


__all__ = ["lower_reg_not"]
