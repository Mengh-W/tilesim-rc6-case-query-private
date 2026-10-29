# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower non-B64 ``Reg::Arange`` from dav_c310 ``vci`` implementation."""

from core.common.entity import DType
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.INT8, DType.INT16, DType.INT32, DType.FP16, DType.FP32}


def lower_reg_arange(
    dst: Value, scalar: Value, dtype: DType, *, order_mode: str = "INCREASE_ORDER"
) -> VfInstOp:
    require_dtype("Reg::Arange", dtype, _SUPPORTED_DTYPES)
    if order_mode not in {"INCREASE_ORDER", "DECREASE_ORDER"}:
        raise NotImplementedError(f"Reg::Arange order mode {order_mode!r} is not modeled")
    return lower_placeholder_instruction(
        "Reg::Arange", "VCI", src=[scalar], dst=[dst], config={"order_mode": order_mode}
    )


__all__ = ["lower_reg_arange"]
