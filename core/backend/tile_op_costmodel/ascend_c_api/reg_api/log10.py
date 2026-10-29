# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Preserve the compound dav_c310 ``Reg::Log10`` operation."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32}


def lower_reg_log10(
    dst: Value, src: Value, mask: Value, dtype: DType, *, algo: str = "INTRINSIC"
) -> VfInstOp:
    require_dtype("Reg::Log10", dtype, _SUPPORTED_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Log10",
        "LOG10_IMPL",
        src=[src, mask],
        dst=[dst],
        config={"algo": algo, "mask_merge_mode": "ZEROING"},
        reason="compound_reg_api_requires_sequence_lowering",
    )


__all__ = ["lower_reg_log10"]
