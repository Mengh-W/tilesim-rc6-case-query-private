# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::StoreUnAlignPost`` to the dav_c310 store-finalization leaf."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_placeholder_instruction, require_dtype

_SOURCE_OP = {"post_update": "VSTAS", "addr_reg": "VSTA", "fixed": "VSTAR"}


def lower_reg_store_un_align_post(
    dst: VfValueEntity,
    unalign: VfValueEntity,
    dtype: DType,
    *,
    address_mode: str = "post_update",
    post_update_stride: int | None = None,
    addr_reg: VfValueEntity | None = None,
) -> VfInstEntity:
    require_dtype("Reg::StoreUnAlignPost", dtype, _B8_B16_B32_B64_DTYPES)
    if address_mode not in _SOURCE_OP:
        raise NotImplementedError(
            f"Reg::StoreUnAlignPost address mode {address_mode!r} is not modeled"
        )
    if address_mode == "addr_reg" and addr_reg is None:
        raise ValueError("Reg::StoreUnAlignPost addr_reg mode requires AddrReg")
    if address_mode != "addr_reg" and addr_reg is not None:
        raise ValueError("Reg::StoreUnAlignPost AddrReg is only valid in addr_reg mode")
    if address_mode == "post_update" and post_update_stride is None:
        raise ValueError(
            "Reg::StoreUnAlignPost post_update mode requires post_update_stride"
        )
    return lower_placeholder_instruction(
        "Reg::StoreUnAlignPost",
        _SOURCE_OP[address_mode],
        src=[dst, unalign, *([addr_reg] if addr_reg is not None else [])],
        dst=[dst],
        config={"address_mode": address_mode, "post_update_stride": post_update_stride},
    )


__all__ = ["lower_reg_store_un_align_post"]
