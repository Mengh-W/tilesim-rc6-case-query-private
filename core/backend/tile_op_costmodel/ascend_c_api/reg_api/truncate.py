# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Truncate`` from dav_c310 ``vtrc`` implementation."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32, DType.BF16}


def lower_reg_truncate(
    dst: Value, src: Value, mask: Value, dtype: DType, *, round_mode: str = "CAST_NONE"
) -> VfInstOp:
    require_dtype("Reg::Truncate", dtype, _SUPPORTED_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Truncate",
        "VTRC",
        src=[src, mask],
        dst=[dst],
        config={
            "round_mode": "CAST_RINT" if round_mode == "CAST_NONE" else round_mode,
            "mask_merge_mode": "ZEROING",
        },
    )


__all__ = ["lower_reg_truncate"]
