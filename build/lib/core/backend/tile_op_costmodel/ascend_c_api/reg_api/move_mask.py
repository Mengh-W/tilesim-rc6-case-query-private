# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::MoveMask<T>`` to ``movp_b16`` or ``movp_b32``."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_B16_DTYPES = {DType.FP16, DType.BF16, DType.INT16}
_B32_DTYPES = {DType.FP32, DType.INT32}


def lower_reg_move_mask(dst: VfValueEntity, dtype: DType) -> VfInstEntity:
    require_dtype("Reg::MoveMask", dtype, _B16_DTYPES | _B32_DTYPES)
    source_op = "MOVP_B16" if dtype in _B16_DTYPES else "MOVP_B32"
    return lower_placeholder_instruction(
        "Reg::MoveMask", source_op, dst=[dst], config={"dtype": dtype.name}
    )


__all__ = ["lower_reg_move_mask"]
