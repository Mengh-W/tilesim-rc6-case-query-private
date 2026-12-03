# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the intrinsic overload of dav_c310 ``Reg::Log``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_masked_instruction

_SUPPORTED_DTYPES = {DType.FP16, DType.FP32}


def lower_reg_log(
    dst: VfValueEntity,
    src: VfValueEntity,
    mask: VfValueEntity,
    dtype: DType,
    *,
    algo: str = "INTRINSIC",
) -> VfInstEntity:
    if algo != "INTRINSIC":
        raise NotImplementedError(f"Reg::Log algorithm {algo!r} requires compound sequence lowering")
    return lower_masked_instruction(
        "Reg::Log", VInst.VLN, dst, [src], mask, dtype, supported=_SUPPORTED_DTYPES
    )


__all__ = ["lower_reg_log"]
