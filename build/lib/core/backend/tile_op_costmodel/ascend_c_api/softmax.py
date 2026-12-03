# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend C ``SoftMax`` lowering for dav_c220 and dav_c310."""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._softmax_common import (
    lower_a2_softmax_like,
    lower_a5_softmax,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(
    TileOpCode.SOFTMAX,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=ArchFamily.A5,
)
def ascend_c_api_softmax(tile_op: TileOpEntity) -> TileOpLatency:
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return lower_a5_softmax(tile_op, flash=False, update=False)
    return lower_a2_softmax_like(tile_op, update=False)


__all__ = ["ascend_c_api_softmax"]
