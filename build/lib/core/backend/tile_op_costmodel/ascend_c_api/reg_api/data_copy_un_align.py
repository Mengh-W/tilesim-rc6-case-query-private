# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower the stateful dav_c310 ``Reg::DataCopyUnAlign`` operation."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_data_copy_un_align(
    memory: VfValueEntity,
    reg: VfValueEntity,
    unalign: VfValueEntity,
    dtype: DType,
    *,
    direction: str,
    addr_reg: VfValueEntity | None = None,
    post_update_stride: int | None = None,
) -> VfInstEntity:
    require_dtype("Reg::DataCopyUnAlign", dtype, _B8_B16_B32_B64_DTYPES)
    if direction not in {"load", "store"}:
        raise NotImplementedError(f"Reg::DataCopyUnAlign direction {direction!r} is not modeled")
    address_mode = "addr_reg" if addr_reg is not None else (
        "post_update" if post_update_stride is not None else "direct"
    )
    source_op = {
        ("load", "direct"): "VLDU",
        ("load", "post_update"): "VLDUS",
        ("load", "addr_reg"): "VLDU",
        ("store", "direct"): "VSTUR",
        ("store", "post_update"): "VSTUS",
        ("store", "addr_reg"): "VSTU",
    }[(direction, address_mode)]
    src = [unalign, memory] if direction == "load" else [memory, reg, unalign]
    if addr_reg is not None:
        src.append(addr_reg)
    dst = [reg, unalign] if direction == "load" else [memory, unalign]
    if post_update_stride is not None:
        dst.append(memory)
    return lower_placeholder_instruction(
        "Reg::DataCopyUnAlign",
        source_op,
        src=src,
        dst=dst,
        config={
            "direction": direction,
            "address_mode": address_mode,
            "post_update_stride": post_update_stride,
        },
    )


__all__ = ["lower_reg_data_copy_un_align"]
