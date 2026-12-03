# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Expose explicit packed-queue sorting to the native-VF engineering models."""
from core.arch.names import ArchFamily
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.backend.tile_op_costmodel.ascend_c_api._packed_sort import lower_packed_sort


@tile_op_handler(TileOpCode.SORT, TileOpType.PLAIN, version=1, arch=ArchFamily.A5)
@tile_op_handler(TileOpCode.MRGSORT, TileOpType.PLAIN, version=1, arch=ArchFamily.A5)
def packed_sort(tile_op: TileOpEntity) -> TileOpLatency:
    if not tile_op.attrs.get('packed_pairs'):
        raise NotImplementedError('A5 plain Sort/MrgSort requires explicit packed_pairs semantics')
    return lower_packed_sort(tile_op)
