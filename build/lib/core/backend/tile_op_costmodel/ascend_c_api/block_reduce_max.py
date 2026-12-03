# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._reduce import lower_fixed_reduce
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.BLOCK_REDUCE_MAX, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_block_reduce_max(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_block_reduce_max` 的职责。"""
    return lower_fixed_reduce(tile_op, VInst.VCGMAX)


__all__ = ["ascend_c_api_block_reduce_max"]
