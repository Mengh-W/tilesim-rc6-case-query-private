# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._state import lower_descriptor_state
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from ._state import memory_operand
from ._scalar import scalar
from .cce_costmodel import evaluate_cce_latency


@tile_op_handler(
    TileOpCode.SET_L2_CACHE_HINT,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_set_l2_cache_hint(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_l2_cache_hint` 的职责。"""
    if len(tile_op.i_operand) != 1:
        raise ValueError("SetL2CacheHint requires one GlobalTensor")
    if tile_op.attrs.get("rw_mode") is None or tile_op.attrs.get("cache_mode") is None:
        raise ValueError("SetL2CacheHint requires rw_mode and cache_mode")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        tensor = tile_op.i_operand[0]
        descriptor = f"GlobalTensor:{tensor.magic}:address"
        mode = tile_op.attrs["cache_mode"]
        mode = {"NORMAL": 1, "DISABLE": 0, "PERSISTENT": 4,
                "CACHE_MODE_NORMAL": 1, "CACHE_MODE_DISABLE": 0,
                "CACHE_MODE_PERSISTENT": 4, "CACHE_MODE_LAST": 2}.get(mode, mode)
        tag = {0: 4, 4: 2}.get(mode, 0)
        leaves = [scalar("AND", descriptor, descriptor, (1 << 60) - 1,
                         input_memory=memory_operand(tensor))]
        if tag:
            leaves.append(scalar("OR", descriptor, descriptor, tag << 60))
        result = evaluate_cce_latency(tile_op, leaves)
        result.metadata.update(state="l2_cache_hint", rw_mode=tile_op.attrs["rw_mode"],
                               cache_mode=mode, pointer_tag=tag,
                               source_note="dav_3510 L2CacheAlter ignores rwMode; updates the address tag")
        return result
    return lower_descriptor_state(tile_op, "l2_cache_hint")


__all__ = ["ascend_c_api_set_l2_cache_hint"]
