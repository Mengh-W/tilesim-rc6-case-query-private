# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskGenWithRegTensor`` to the dav_c310 ``movvp`` leaf."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.BF16, DType.INT16, DType.FP32, DType.INT32}


def lower_reg_mask_gen_with_reg_tensor(
    dst: Value, src: Value, dtype: DType, *, offset: int = 0
) -> VfInstOp:
    require_dtype("Reg::MaskGenWithRegTensor", dtype, _SUPPORTED_DTYPES)
    max_offset = 15 if dtype.size == 2 else 31
    if not isinstance(offset, int) or not 0 <= offset <= max_offset:
        raise ValueError(
            f"Reg::MaskGenWithRegTensor offset must be in [0, {max_offset}] for {dtype.name}"
        )
    return lower_placeholder_instruction(
        "Reg::MaskGenWithRegTensor",
        "MOVVP",
        src=[src],
        dst=[dst],
        config={"dtype": dtype.name, "offset": offset},
    )


__all__ = ["lower_reg_mask_gen_with_reg_tensor"]
