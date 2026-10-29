# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::FusedMulDstAdd`` to the dav_c310 ``vmadd`` leaf."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.BF16, DType.FP32}


def lower_reg_fused_mul_dst_add(
    dst: Value, src0: Value, src1: Value, mask: Value, dtype: DType
) -> VfInstOp:
    require_dtype("Reg::FusedMulDstAdd", dtype, _SUPPORTED_DTYPES)
    return lower_placeholder_instruction(
        "Reg::FusedMulDstAdd",
        "VMADD",
        src=[dst, src0, src1, mask],
        dst=[dst],
        config={"mask_merge_mode": "MERGING"},
    )


__all__ = ["lower_reg_fused_mul_dst_add"]
