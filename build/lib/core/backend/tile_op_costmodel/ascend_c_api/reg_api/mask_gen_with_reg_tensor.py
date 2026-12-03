# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MaskGenWithRegTensor`` to the dav_c310 ``movvp`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.FP16, DType.BF16, DType.INT16, DType.FP32, DType.INT32}


def lower_reg_mask_gen_with_reg_tensor(
    dst: VfValueEntity, src: VfValueEntity, dtype: DType, *, offset: int = 0
) -> VfInstEntity:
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
