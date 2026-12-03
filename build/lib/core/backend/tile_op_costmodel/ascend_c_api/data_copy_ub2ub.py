# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import operand_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.DATA_COPY_UB2UB, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_data_copy_ub2ub(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_data_copy_ub2ub` 的职责。"""
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError("DataCopyUB2UB requires one input and one output tensor")
    dtype = operand_dtype(tile_op)
    shape = [int(dim) for dim in tile_op.o_operand[0].shape]
    default_block_count = int(math.prod(shape[:-1])) if len(shape) > 1 else 1
    row_elements = shape[-1] if shape else 1
    default_block_len = max(1, math.ceil(row_elements * dtype.size / 32))
    args = {
        "blockCount": _non_negative_int(tile_op, "block_count", default_block_count),
        "blockLen": _non_negative_int(tile_op, "block_len", default_block_len),
        "srcStride": _non_negative_int(tile_op, "src_stride", 0),
        "dstStride": _non_negative_int(tile_op, "dst_stride", 0),
    }
    args["bytes"] = args["blockCount"] * args["blockLen"] * 32
    return evaluate_cce_latency(
        tile_op,
        [CceInst(VInst.COPY_UBUF_TO_UBUF, dtype=dtype, repeat=args["blockCount"], args=args)],
    )


def _non_negative_int(tile_op: TileOpEntity, name: str, default: int) -> int:
    """处理 `_non_negative_int` 的职责。"""
    value = tile_op.attrs.get(name, default)
    if value is None:
        value = default
    if not isinstance(value, int) or value < 0:
        raise ValueError(f"DataCopyUB2UB {name} must be a non-negative int")
    return value


__all__ = ["ascend_c_api_data_copy_ub2ub"]
