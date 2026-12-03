# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_count_mode, lower_mask_mode
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_unary,
    lower_mask_unary,
    lower_reg_abs,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.ABS, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_abs(tile_op: TileOpEntity) -> TileOpLatency:
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            return lower_mask_unary(
                tile_op, api_name="Abs", terminal=VInst.VABS, lowerer=lower_reg_abs,
                supported={DType.INT16, DType.INT32, DType.FP16, DType.FP32},
            )
        return lower_continuous_unary(
            tile_op, api_name="Abs", terminal=VInst.VABS, lowerer=lower_reg_abs,
            supported={
                DType.INT8,
                DType.INT16,
                DType.INT32,
                DType.INT64,
                DType.FP16,
                DType.FP32,
            },
        )
    """处理 `ascend_c_api_abs` 的职责。"""
    if tile_op.attrs.get("overload") == "mask":
        return lower_mask_mode(tile_op, VInst.VABS, supported={DType.FP16, DType.FP32}, operand_kind="unary")
    return lower_count_mode(
        tile_op, VInst.VABS, supported={DType.FP16, DType.FP32}, operand_kind="unary"
    )


__all__ = ["ascend_c_api_abs"]
