# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType, DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


_FULL_MASK = -1
_HALF_TYPE_LEN = 64
_DEFAULT_BLOCK_SIZE = 256


@tile_op_handler(opcode=TileOpCode.SET_MASK, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_set_mask(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_mask` 的职责。"""

    # Source: official_api/by_arch/generic/basic/mask_atomic/SetMask.hpp,
    # kernel_utils_base.h fragments for AscendCUtils::SetMask (lines 195-275).
    if not tile_op.attrs.get("is_set_mask", True):
        return _empty_latency(tile_op)
    if tile_op.attrs.get("core_type", CoreType.AIV) is CoreType.AIC:
        return _empty_latency(tile_op)

    if "cce_args" in tile_op.attrs:
        cce_args = list(tile_op.attrs["cce_args"])
        if len(cce_args) != 2:
            raise ValueError("SetMask cce_args must contain [mask_high, mask_low]")
    elif "len" in tile_op.attrs:
        dtype = tile_op.attrs.get("dtype")
        if not isinstance(dtype, DType):
            raise TypeError(f"SetMask dtype must be DType, got {type(dtype).__name__}")
        if dtype.size <= 0:
            raise ValueError("SetMask len overload requires a concrete dtype")
        length = tile_op.attrs["len"]
        if not isinstance(length, int) or isinstance(length, bool):
            raise TypeError("SetMask len must be an integer")
        cce_args = list(_mask_for_len(length, dtype))
    else:
        raise ValueError("SetMask requires either cce_args or len")

    return evaluate_cce_latency(tile_op, [CceInst(VInst.VMASK, args={"cce_args": cce_args})])

def _mask_for_len(length: int, dtype: DType) -> tuple[int, int]:
    """处理 `_mask_for_len` 的职责。"""
    if length < 0:
        raise ValueError("SetMask len must be non-negative")
    type_len = _DEFAULT_BLOCK_SIZE // dtype.size
    if length == _HALF_TYPE_LEN:
        return 0, _FULL_MASK
    if length == type_len or length >= _HALF_TYPE_LEN * 2:
        return _FULL_MASK, _FULL_MASK
    mask_high = (1 << (length - _HALF_TYPE_LEN)) - 1 if length > _HALF_TYPE_LEN else 0
    mask_low = _FULL_MASK if length > _HALF_TYPE_LEN else (1 << length) - 1
    return mask_high, mask_low


def _empty_latency(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `_empty_latency` 的职责。"""
    return evaluate_cce_latency(tile_op, [])


__all__ = ["ascend_c_api_set_mask"]
