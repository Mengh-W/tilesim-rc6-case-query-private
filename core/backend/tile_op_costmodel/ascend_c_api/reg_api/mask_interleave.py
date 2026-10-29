# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskInterleave`` predicate layout conversion."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_mask_interleave(
    dst0: Value, dst1: Value, src0: Value, src1: Value, dtype: DType
) -> VfInstOp:
    require_dtype("Reg::MaskInterleave", dtype, _B8_B16_B32_DTYPES)
    return lower_placeholder_instruction(
        "Reg::MaskInterleave",
        f"PINTLV_B{dtype.size * 8}",
        src=[src0, src1],
        dst=[dst0, dst1],
    )


__all__ = ["lower_reg_mask_interleave"]
