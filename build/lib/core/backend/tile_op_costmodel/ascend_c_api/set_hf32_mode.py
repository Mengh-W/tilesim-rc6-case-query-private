# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._state import lower_direct_state
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from .cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(
    TileOpCode.SET_HF32_MODE,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_set_hf32_mode(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_hf32_mode` 的职责。"""
    mode = tile_op.attrs.get("mode")
    if mode not in {True, False, 0, 1, "ENABLE", "DISABLE"}:
        raise ValueError("SetHF32Mode mode must be ENABLE/DISABLE or bool")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        register = f"{tile_op.magic}:ctrl"
        enabled = mode in {True, 1, "ENABLE"}
        return evaluate_cce_latency(tile_op, [
            CceInst(VInst.GET_CTRL, args={"src": "CTRL", "dst": register}),
            CceInst(VInst.SBITSET1 if enabled else VInst.SBITSET0,
                    args={"src": register, "dst": register, "bit": 46}),
            CceInst(VInst.SET_CTRL, args={"src": register, "dst": "CTRL"}),
        ])
    return lower_direct_state(tile_op, VInst.SET_HF32_MODE)


__all__ = ["ascend_c_api_set_hf32_mode"]
