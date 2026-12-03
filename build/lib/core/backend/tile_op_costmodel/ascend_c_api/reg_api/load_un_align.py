# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::LoadUnAlign`` to dav_c310 ``vldus``/``vldu``."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_load_un_align(
    dst: VfValueEntity,
    unalign: VfValueEntity,
    src: VfValueEntity,
    dtype: DType,
    *,
    post_update_stride: int | None = None,
    addr_reg: VfValueEntity | None = None,
    address_increment: int | None = None,
) -> VfInstEntity:
    require_dtype("Reg::LoadUnAlign", dtype, _B8_B16_B32_B64_DTYPES)
    if addr_reg is not None and address_increment is None:
        raise ValueError("Reg::LoadUnAlign AddrReg overload requires address_increment")
    if addr_reg is not None and post_update_stride is not None:
        raise ValueError("Reg::LoadUnAlign cannot combine AddrReg and scalar post-update")
    source_op = "VLDU" if addr_reg is not None else "VLDUS"
    src_values = [unalign, src, *([addr_reg] if addr_reg is not None else [])]
    dst_values = [dst, unalign]
    if post_update_stride is not None or addr_reg is not None:
        dst_values.append(src)
    return lower_placeholder_instruction(
        "Reg::LoadUnAlign",
        source_op,
        src=src_values,
        dst=dst_values,
        config={
            "address_mode": "AddrReg" if addr_reg is not None else "Scalar",
            "post_update_stride": post_update_stride,
            "address_increment": address_increment,
        },
    )


__all__ = ["lower_reg_load_un_align"]
