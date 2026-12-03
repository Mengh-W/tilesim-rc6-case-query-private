# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower aligned load/store overloads of dav_c310 ``Reg::DataCopy``."""

from core.common.entity import DType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import _B8_B16_B32_B64_DTYPES, lower_source_instruction, require_dtype


def lower_reg_data_copy(
    dst: VfValueEntity,
    src: VfValueEntity,
    dtype: DType,
    *,
    direction: str,
    mask: VfValueEntity | None = None,
    second_reg: VfValueEntity | None = None,
    addr_reg: VfValueEntity | None = None,
    post_update_stride: int | None = None,
    data_block_stride: int | None = None,
    load_dist: str = "DIST_NORM",
) -> VfInstEntity:
    require_dtype("Reg::DataCopy", dtype, _B8_B16_B32_B64_DTYPES)
    if direction not in {"load", "store"}:
        raise NotImplementedError(f"Reg::DataCopy direction {direction!r} is not modeled")
    if direction == "store" and mask is None:
        raise ValueError("Reg::DataCopy store overload requires a mask")

    dependencies = [src, *([second_reg] if second_reg is not None else [])]
    if mask is not None:
        dependencies.append(mask)
    if addr_reg is not None:
        dependencies.append(addr_reg)
    outputs = [dst, *([second_reg] if direction == "load" and second_reg is not None else [])]
    if direction == "load" and post_update_stride is not None:
        outputs.append(src)

    post_update = post_update_stride is not None
    if direction == "load":
        source_op = "VLDS" if post_update else "VLD"
        inst = VInst.VLDS if post_update else None
    else:
        source_op = "VSTS" if post_update else "VST"
        inst = VInst.VSTS if post_update else None
    return lower_source_instruction(
        "Reg::DataCopy",
        source_op,
        inst=inst,
        src=dependencies,
        dst=outputs,
        config={
            "direction": direction,
            "load_dist": load_dist,
            "dual_register": second_reg is not None,
            "address_mode": "addr_reg" if addr_reg is not None else (
                "post_update" if post_update_stride is not None else "direct"
            ),
            "post_update_stride": post_update_stride,
            "data_block_stride": data_block_stride,
        },
    )


__all__ = ["lower_reg_data_copy"]
