# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(opcode=TileOpCode.RESET_MASK, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_reset_mask(tile_op: TileOpEntity) -> TileOpLatency:
    # Source: official_api/by_arch/generic/basic/mask_atomic/SetVectorMask.hpp,
    # kernel_common.h ResetMask -> ResetMaskImpl; kernel_reg.h lines 94-98.
    # ResetMaskImpl calls set_vector_mask(FULL_MASK, FULL_MASK) only on AIV.
    """处理 `ascend_c_api_reset_mask` 的职责。"""
    cce_list = []
    if tile_op.attrs.get("core_type", CoreType.AIV) is not CoreType.AIC:
        cce_list.append(CceInst(VInst.VMASK, args={"cce_args": [-1, -1]}))
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_reset_mask"]
