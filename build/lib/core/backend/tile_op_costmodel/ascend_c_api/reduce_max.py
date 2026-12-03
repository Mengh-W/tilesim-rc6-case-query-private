# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 reduce_max 相关实现。"""
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._reduce_api import lower_reduce
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_reg_max,
    lower_reg_reduce_max,
    lower_tensor_reduce,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.REDUCE_MAX, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_reduce_max(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_reduce_max` 的职责。"""
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    if arch is ArchFamily.A5 and "overload" in tile_op.attrs:
        return lower_tensor_reduce(
            tile_op,
            api_name="ReduceMax",
            terminal=VInst.VCMAX,
            elementwise_lowerer=lower_reg_max,
            register_lowerer=lower_reg_reduce_max,
        )
    return lower_reduce(tile_op, VInst.VCMAX)


__all__ = ["ascend_c_api_reduce_max"]
