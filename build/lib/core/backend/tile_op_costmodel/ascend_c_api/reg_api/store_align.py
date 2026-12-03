# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower ``Reg::StoreAlign`` from dav_c310 ``kernel_reg_compute_datacopy_impl.h``."""

from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfValueEntity

from ._instruction import lower_placeholder_instruction


def lower_reg_store_align(
    dst: VfValueEntity,
    src: VfValueEntity,
    mask: VfValueEntity | None = None,
    *,
    store_dist: str = "DIST_NORM",
    data_copy_mode: str | None = None,
    block_stride: int | None = None,
    post_update_stride: int | None = None,
) -> VfInstEntity:
    """Lower aligned, distributed and data-block store overloads."""

    if data_copy_mode is not None and mask is None:
        raise ValueError("Reg::StoreAlign data-copy overload requires a mask")
    if block_stride is not None and data_copy_mode is None:
        raise ValueError("Reg::StoreAlign block_stride requires data_copy_mode")

    config = {
        "source_api": "Reg::StoreAlign",
        "store_dist": store_dist,
        "data_copy_mode": data_copy_mode,
        "block_stride": block_stride,
        "post_update_stride": post_update_stride,
    }
    if store_dist == "DIST_PACK" and mask is None:
        return lower_placeholder_instruction(
            "Reg::StoreAlign",
            "VSTS_DIST_PACK",
            src=[src],
            dst=[dst],
            config=config,
        )
    return VfInstEntity(
        VInst.VSTS.mnemonic,
        src=[v.value_id for v in [src, *([mask] if mask is not None else [])]],
        dst=[dst.value_id],
        attrs=config,
    )


__all__ = ["lower_reg_store_align"]
