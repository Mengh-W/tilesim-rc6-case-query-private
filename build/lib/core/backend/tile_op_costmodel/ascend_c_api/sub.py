# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import (
    is_last_axis_broadcast_binary,
    lower_count_mode,
    lower_legacy_broadcast,
    lower_mask_mode,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_binary,
    lower_mask_binary,
    lower_reg_sub,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SUB, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_sub(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_sub` 的职责。"""
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            return lower_mask_binary(
                tile_op, api_name="Sub", terminal=VInst.VSUB, lowerer=lower_reg_sub,
                supported={DType.INT16, DType.BF16, DType.INT32, DType.FP16, DType.FP32},
            )
        return lower_continuous_binary(
            tile_op, api_name="Sub", terminal=VInst.VSUB, lowerer=lower_reg_sub,
            supported={
                DType.UINT8,
                DType.INT8,
                DType.INT16,
                DType.BF16,
                DType.INT32,
                DType.FP16,
                DType.FP32,
                DType.INT64,
                DType.UINT64,
            },
        )
    if tile_op.attrs.get("overload") == "mask":
        return lower_mask_mode(
            tile_op, VInst.VSUB, supported={DType.FP16, DType.FP32}, operand_kind="binary"
        )
    if is_last_axis_broadcast_binary(tile_op):
        return lower_legacy_broadcast(tile_op)
    return lower_count_mode(
        tile_op, VInst.VSUB, supported={DType.FP16, DType.FP32}, operand_kind="binary"
    )


__all__ = ["ascend_c_api_sub"]
