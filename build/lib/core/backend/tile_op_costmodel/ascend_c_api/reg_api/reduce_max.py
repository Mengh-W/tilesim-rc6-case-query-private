# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::ReduceMax`` to the dav_c310 ``vcmax`` leaf."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_masked_instruction

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32, DType.INT16, DType.INT32}


def lower_reg_reduce_max(dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity, dtype: DType) -> VfInstEntity:
    return lower_masked_instruction(
        "Reg::ReduceMax", VInst.VCMAX, dst, [src], mask, dtype, supported=_SUPPORTED_DTYPES
    )


__all__ = ["lower_reg_reduce_max"]
