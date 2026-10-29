# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::And`` from dav_c310 vector logical implementation."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import _B8_B16_B32_DTYPES, lower_masked_instruction


def lower_reg_and(dst: Value, src0: Value, src1: Value, mask: Value, dtype: DType) -> VfInstOp:
    return lower_masked_instruction(
        "Reg::And", VInst.VAND, dst, [src0, src1], mask, dtype, supported=_B8_B16_B32_DTYPES
    )


__all__ = ["lower_reg_and"]
