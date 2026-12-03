# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::GatherMask`` to the dav_c310 ``vsqz`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {
    DType.UINT8,
    DType.INT8,
    DType.INT16,
    DType.INT32,
    DType.FP16,
    DType.FP32,
}


def lower_reg_gather_mask(
    dst: VfValueEntity, src: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::GatherMask", dtype, _SUPPORTED_DTYPES)
    return lower_placeholder_instruction(
        "Reg::GatherMask",
        "VSQZ",
        src=[src, mask],
        dst=[dst],
        config={"mask_merge_mode": "ZEROING"},
    )


__all__ = ["lower_reg_gather_mask"]
