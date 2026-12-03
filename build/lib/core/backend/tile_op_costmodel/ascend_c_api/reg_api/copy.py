# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the RegTensor overloads of dav_c310 ``Reg::Copy``."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_copy(
    dst: VfValueEntity, src: VfValueEntity, dtype: DType, *, mask: VfValueEntity | None = None
) -> VfInstEntity:
    require_dtype("Reg::Copy", dtype, _B8_B16_B32_B64_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Copy",
        "VMOV",
        src=[src, *([mask] if mask is not None else [])],
        dst=[dst],
        config={"masked": mask is not None},
    )


__all__ = ["lower_reg_copy"]
