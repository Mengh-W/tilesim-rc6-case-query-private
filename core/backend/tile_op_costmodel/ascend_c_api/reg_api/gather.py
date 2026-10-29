# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower memory and register overloads of dav_c310 ``Reg::Gather``."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import _B8_B16_B32_DTYPES, lower_placeholder_instruction, require_dtype


def lower_reg_gather(
    dst: Value,
    src: Value,
    index: Value,
    dtype: DType,
    *,
    mask: Value | None = None,
    mode: str = "memory",
) -> VfInstOp:
    require_dtype("Reg::Gather", dtype, _B8_B16_B32_DTYPES)
    if mode not in {"memory", "memory_b", "register"}:
        raise NotImplementedError(f"Reg::Gather mode {mode!r} is not modeled")
    if mode != "register" and mask is None:
        raise ValueError("Reg::Gather memory overload requires a mask")
    source_op = {"memory": "VGATHER2", "memory_b": "VGATHERB", "register": "VSELR"}[mode]
    return lower_placeholder_instruction(
        "Reg::Gather",
        source_op,
        src=[src, index, *([mask] if mask is not None else [])],
        dst=[dst],
        config={"gather_mode": mode},
    )


__all__ = ["lower_reg_gather"]
