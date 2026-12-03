"""Ascend C Rsqrt -> native VRSQRT on dav-c220 (FP16/FP32).

Source: asc/impl/basic_api/dav_c220/kernel_operator_vec_unary_impl.h,
RsqrtImpl count and mask overloads. No implicit cast or refinement sequence.
Timing requires the target's own VRSQRT profile; there is no VSQRT proxy.
"""
from dataclasses import replace
from math import prod

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_count_mode, lower_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.RSQRT, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3])
def ascend_c_api_rsqrt(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("Rsqrt requires one source and one destination")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if src.buffer_type is not MemLoc.UB or dst.buffer_type is not MemLoc.UB:
        raise ValueError("Rsqrt requires UB src/dst")
    if src.data_type_str is not dst.data_type_str:
        raise ValueError("Rsqrt requires matching src/dst dtypes")
    supported = {DType.FP16, DType.FP32}
    overload = tile_op.attrs.get("overload", "count")
    if src.data_type_str not in supported:
        raise NotImplementedError("dav-c220 Rsqrt supports FP16/FP32 only")
    strides = {}
    for name, default, limit in (("dst_block_stride", 1, 65535), ("src_block_stride", 1, 65535),
                                 ("dst_repeat_stride", 8, 255), ("src_repeat_stride", 8, 255)):
        value = tile_op.attrs.get(name, default)
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= limit:
            raise ValueError(f"Rsqrt {name} must be an int in [0, {limit}]")
        strides[name] = value
    if overload == "mask":
        repeat = tile_op.attrs.get("repeat_time", 1)
        if isinstance(repeat, bool) or not isinstance(repeat, int) or not 0 <= repeat <= 255:
            raise ValueError("Rsqrt repeat_time must be in [0, 255]")
        instructions = []
        if tile_op.attrs.get("is_set_mask", True):
            mask = tile_op.attrs.get("mask")
            width = 256 // src.data_type_str.size
            mask = width if mask is None else mask
            if isinstance(mask, int) and not isinstance(mask, bool) and 0 < mask <= width:
                attrs = {"len": mask, "dtype": src.data_type_str}
            elif isinstance(mask, (list, tuple)) and len(mask) == 2 and all(
                isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 2**64 for v in mask
            ) and (src.data_type_str is DType.FP16 or mask[1] == 0):
                attrs = {"cce_args": [mask[1], mask[0]]}
            else:
                raise ValueError("Rsqrt mask must fit the FP16/FP32 predicate width")
            instructions.extend(lower_child(tile_op, TileOpCode.SET_MASK, attrs=attrs).cce_list)
        instructions.append(CceInst(VInst.VRSQRT, dtype=src.data_type_str, repeat=repeat, args={
            "dstBlockStride": strides["dst_block_stride"], "srcBlockStride": strides["src_block_stride"],
            "dstRepeatStride": strides["dst_repeat_stride"], "srcRepeatStride": strides["src_repeat_stride"],
            "mask_overload": True,
        }))
        result = evaluate_cce_latency(tile_op, instructions)
        result.metadata["timing_scope"] = "contiguous repeats calibrated; arbitrary stride and sparse mask timing uncalibrated"
        return result
    if overload != "count":
        raise NotImplementedError(f"Rsqrt overload {overload!r} is not modeled")
    if any(value != (8 if "repeat" in name else 1) for name, value in strides.items()):
        raise ValueError("Rsqrt count overload uses fixed contiguous strides")
    count = tile_op.attrs.get("count")
    if count is None:
        count = prod(dst.shape)
    if isinstance(count, bool) or not isinstance(count, int) or not 0 < count <= min(prod(src.shape), prod(dst.shape), 2**31-1):
        raise ValueError("Rsqrt count must be a positive int within src/dst capacity")
    tile_op = replace(tile_op, attrs={**tile_op.attrs, "count": count})
    return lower_count_mode(tile_op, VInst.VRSQRT, supported=supported, operand_kind="unary")


__all__ = ["ascend_c_api_rsqrt"]
