# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._state import lower_direct_state
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from .cce_costmodel import evaluate_cce_latency
from ._state import memory_operand
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(
    TileOpCode.DATA_CACHE_CLEAN_AND_INVALID,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_data_cache_clean_and_invalid(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_data_cache_clean_and_invalid` 的职责。"""
    if len(tile_op.i_operand) != 1:
        raise ValueError("DataCacheCleanAndInvalid requires one tensor")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        cache_line = tile_op.attrs.get("cache_line", "SINGLE_CACHE_LINE")
        direction = tile_op.attrs.get("dcci_dst", "CACHELINE_OUT")
        cache_line = {"SINGLE_CACHE_LINE": 0, "ENTIRE_DATA_CACHE": 1}.get(cache_line, cache_line)
        direction = {"CACHELINE_ALL": 0, "CACHELINE_UB": 1, "CACHELINE_OUT": 2, "CACHELINE_ATOMIC": 3}.get(direction, direction)
        return evaluate_cce_latency(tile_op, [CceInst(VInst.DCCI, args={
            "src": memory_operand(tile_op.i_operand[0]), "cache_line": cache_line, "direction": direction})])
    return lower_direct_state(tile_op, VInst.DATA_CACHE_CLEAN_AND_INVALID)


__all__ = ["ascend_c_api_data_cache_clean_and_invalid"]
