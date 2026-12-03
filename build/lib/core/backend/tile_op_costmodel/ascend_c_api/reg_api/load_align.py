# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::LoadAlign`` from dav_c310 ``kernel_reg_compute_datacopy_impl.h``."""

from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfValueEntity
from ._instruction import lower_source_instruction


def lower_reg_load_align_data_block(
    dst: VfValueEntity, src: VfValueEntity, address: VfValueEntity, mask: VfValueEntity, *,
    block_stride: int, repeat_stride: int,
) -> VfInstEntity:
    """dav_3510 DATA_BLOCK_COPY/POST_MODE_UPDATE uses VSLDB, not VLDS.

    The address is a mutable byte offset relative to the UB source. Both
    strides are in 32-byte blocks, independently of the element dtype.
    """
    if any(type(x) is not int or not 0 <= x <= 65535 for x in (block_stride, repeat_stride)):
        raise ValueError("Reg::LoadAlign data block strides must be uint16")
    return lower_source_instruction(
        "Reg::LoadAlign", "VSLDB", src=[src, address, mask], dst=[dst, address],
        config={"data_copy_mode": "DATA_BLOCK_COPY", "address_mode": "post_update",
                "src_block_stride": block_stride, "src_repeat_stride": repeat_stride,
                "stride_unit_bytes": 32, "packed_stride": (block_stride << 16) | repeat_stride,
                "post_update_bytes": repeat_stride * 32, "address_base": src.value_id},
    )


def lower_reg_load_align(
    dst: VfValueEntity,
    src: VfValueEntity,
    *,
    mask: VfValueEntity | None = None,
    load_dist: str = "DIST_NORM",
    data_copy_mode: str | None = None,
    block_stride: int | None = None,
    post_update_stride: int | None = None,
    dependencies: list[VfValueEntity] | None = None,
) -> VfInstEntity:
    """Lower aligned, distributed, data-block and post-update load overloads."""

    if data_copy_mode is not None and mask is None:
        raise ValueError("Reg::LoadAlign data-copy overload requires a mask")
    if block_stride is not None and data_copy_mode is None:
        raise ValueError("Reg::LoadAlign block_stride requires data_copy_mode")

    return VfInstEntity(
        VInst.VLDS.mnemonic,
        src=[v.value_id for v in [src, *([mask] if mask is not None else []), *(dependencies or [])]],
        dst=[dst.value_id],
        attrs={
            "source_api": "Reg::LoadAlign",
            "load_dist": load_dist,
            "data_copy_mode": data_copy_mode,
            "block_stride": block_stride,
            "post_update_stride": post_update_stride,
        },
    )


__all__ = ["lower_reg_load_align", "lower_reg_load_align_data_block"]
