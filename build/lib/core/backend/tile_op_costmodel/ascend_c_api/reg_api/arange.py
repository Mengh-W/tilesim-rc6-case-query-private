# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Lower non-B64 ``Reg::Arange`` from dav_c310 ``vci`` implementation."""

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity

from ._instruction import lower_placeholder_instruction, require_dtype

_SUPPORTED_DTYPES = {DType.INT8, DType.INT16, DType.INT32, DType.FP16, DType.FP32}


def lower_reg_arange(
    dst: VfValueEntity, scalar: VfValueEntity, dtype: DType, *, order_mode: str = "INCREASE_ORDER"
) -> VfInstEntity:
    require_dtype("Reg::Arange", dtype, _SUPPORTED_DTYPES)
    if order_mode not in {"INCREASE_ORDER", "DECREASE_ORDER"}:
        raise NotImplementedError(f"Reg::Arange order mode {order_mode!r} is not modeled")
    return lower_placeholder_instruction(
        "Reg::Arange", "VCI", src=[scalar], dst=[dst], config={"order_mode": order_mode}
    )


__all__ = ["lower_reg_arange"]
