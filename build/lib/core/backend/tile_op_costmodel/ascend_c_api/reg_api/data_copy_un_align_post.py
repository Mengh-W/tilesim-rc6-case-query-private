# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower dav_c310 ``Reg::DataCopyUnAlignPost`` store finalization."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_data_copy_un_align_post(
    dst: VfValueEntity,
    unalign: VfValueEntity,
    dtype: DType,
    *,
    addr_reg: VfValueEntity | None = None,
    post_update_stride: int | None = None,
) -> VfInstEntity:
    require_dtype("Reg::DataCopyUnAlignPost", dtype, _B8_B16_B32_B64_DTYPES)
    if addr_reg is not None and post_update_stride is not None:
        raise ValueError("Reg::DataCopyUnAlignPost accepts either AddrReg or post-update stride")
    address_mode = "addr_reg" if addr_reg is not None else (
        "post_update" if post_update_stride is not None else "direct"
    )
    source_op = {"addr_reg": "VSTA", "post_update": "VSTAS", "direct": "VSTAR"}[address_mode]
    return lower_placeholder_instruction(
        "Reg::DataCopyUnAlignPost",
        source_op,
        src=[dst, unalign, *([addr_reg] if addr_reg is not None else [])],
        dst=[dst, unalign],
        config={"address_mode": address_mode, "post_update_stride": post_update_stride},
    )


__all__ = ["lower_reg_data_copy_un_align_post"]
