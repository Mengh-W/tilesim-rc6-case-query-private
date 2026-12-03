# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._state import lower_direct_state
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(
    TileOpCode.SET_HF32,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_set_hf32(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_hf32` 的职责。"""
    trans_mode = tile_op.attrs.get("trans_mode", 0)
    if trans_mode not in {0, 1}:
        raise ValueError("SetHF32 trans_mode must be 0 or 1")
    return lower_direct_state(tile_op, VInst.SET_HF32_MODE, model_status="matmul_state")


__all__ = ["ascend_c_api_set_hf32"]
