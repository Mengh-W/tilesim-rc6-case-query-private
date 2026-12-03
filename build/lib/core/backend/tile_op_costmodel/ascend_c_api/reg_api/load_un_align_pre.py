# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::LoadUnAlignPre`` to dav_c310 ``vldas``/``vlda``."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_load_un_align_pre(
    unalign: VfValueEntity, src: VfValueEntity, dtype: DType, *, addr_reg: VfValueEntity | None = None
) -> VfInstEntity:
    require_dtype("Reg::LoadUnAlignPre", dtype, _B8_B16_B32_B64_DTYPES)
    source_op = "VLDA" if addr_reg is not None else "VLDAS"
    return lower_placeholder_instruction(
        "Reg::LoadUnAlignPre",
        source_op,
        src=[src, *([addr_reg] if addr_reg is not None else [])],
        dst=[unalign],
        config={"address_mode": "AddrReg" if addr_reg is not None else "Scalar"},
    )


__all__ = ["lower_reg_load_un_align_pre"]
