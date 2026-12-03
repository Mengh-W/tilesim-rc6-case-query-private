# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(opcode=TileOpCode.SET_VECTOR_MASK, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_set_vector_mask(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_vector_mask` 的职责。"""
    cce_list = [CceInst(VInst.VMASK, args={"cce_args": tile_op.attrs["cce_args"]})]
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_set_vector_mask"]
