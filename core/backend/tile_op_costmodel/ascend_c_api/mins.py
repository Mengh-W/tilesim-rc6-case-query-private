# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend C Mins lowering for A2/A3 and A5."""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_count_mode, lower_mask_mode
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_scalar, lower_reg_mins,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.MINS, TileOpType.ASCEND_C_API, version=1,
                 arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_mins(tile_op: TileOpEntity) -> TileOpLatency:
    if (tile_op.context.arc_config.arch_family is ArchFamily.A5
            and tile_op.attrs.get("overload", "count") in {None, "count"}):
        count = tile_op.attrs.get("count")
        if count is not None and not isinstance(count, int):
            raise NotImplementedError("mins: unresolved or unpriced A5 workload; structural DSL only")
        return lower_continuous_scalar(
            tile_op, api_name="Mins", terminal=VInst.VMINS,
            lowerer=lower_reg_mins, supported={DType.FP16, DType.FP32, DType.INT32},
        )
    if tile_op.attrs.get("overload") == "mask":
        return lower_mask_mode(
            tile_op, VInst.VMINS, supported={DType.FP16, DType.FP32}, operand_kind="scalar"
        )
    return lower_count_mode(
        tile_op,
        VInst.VMINS,
        supported={DType.FP16, DType.FP32},
        operand_kind="scalar",
        wrapper_mask=True,
    )


__all__ = ["ascend_c_api_mins"]
