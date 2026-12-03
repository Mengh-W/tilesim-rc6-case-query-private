# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::Scatter`` to the dav_c310 ``vscatter`` leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_scatter(
    dst: VfValueEntity, src: VfValueEntity, index: VfValueEntity, mask: VfValueEntity, dtype: DType
) -> VfInstEntity:
    require_dtype("Reg::Scatter", dtype, _B8_B16_B32_DTYPES)
    return lower_placeholder_instruction(
        "Reg::Scatter",
        "VSCATTER",
        src=[dst, src, index, mask],
        dst=[dst],
    )


__all__ = ["lower_reg_scatter"]
