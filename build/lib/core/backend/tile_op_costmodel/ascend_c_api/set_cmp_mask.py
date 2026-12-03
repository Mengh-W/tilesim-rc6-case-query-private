# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.common.entity import DType
from core.common.cce_vinst import CcePipe
from ._state import memory_operand


@tile_op_handler(TileOpCode.SET_CMP_MASK, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_set_cmp_mask(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_cmp_mask` 的职责。"""
    if not tile_op.i_operand:
        raise ValueError("SetCmpMask requires one input tensor")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        memory = memory_operand(tile_op.i_operand[0])
        leaves = [CceInst(VInst.PIPE_BARRIER, args={"pipe": CcePipe.PIPE_ALL})]
        for word, name in enumerate(("g_cmpMaskLow", "g_cmpMaskHigh")):
            register = f"{tile_op.magic}:mask_{word}"
            leaves.extend([
                CceInst(VInst.SCALAR_UB_LOAD, dtype=DType.UINT64,
                        args={"src": memory, "byte_offset": word * 8, "dst": register}),
                CceInst(VInst.SCALAR_OP, dtype=DType.UINT64,
                        args={"op": "STORE", "src": register, "dst": name,
                              "storage": "block_local", "bytes": 8}),
            ])
        leaves.append(CceInst(VInst.PIPE_BARRIER, args={"pipe": CcePipe.PIPE_ALL}))
        return evaluate_cce_latency(tile_op, leaves)
    return evaluate_cce_latency(
        tile_op,
        [CceInst(VInst.SET_CMP_MASK, dtype=tile_op.i_operand[0].data_type_str)],
    )


__all__ = ["ascend_c_api_set_cmp_mask"]
