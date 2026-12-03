# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from math import prod

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.vector_steps import repeat_for_elements
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from .reg_api import (evaluate_structured_segment, lower_reg_create_mask, mask_value, reg_value, require_matching_ub_operands, tensor_value)
from .reg_api._instruction import lower_source_instruction
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(TileOpCode.BRCB, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_brcb(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_brcb` 的职责。"""
    builder = VfSegmentBuilder()
    dtype = require_dtype(tile_op, {DType.FP16, DType.FP32})
    repeat = tile_op.attrs.get("repeat_time")
    if repeat is None:
        repeat = repeat_for_elements(tile_op.context.arc_config, dtype, element_count(tile_op))
    if not isinstance(repeat, int) or repeat < 0:
        raise ValueError("Brcb repeat_time must be a non-negative int")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _a5_brcb(tile_op, dtype, repeat, builder=builder)
    args = {
        "dstBlockStride": tile_op.attrs.get("dst_block_stride", 1),
        "dstRepeatStride": tile_op.attrs.get("dst_repeat_stride", 8),
    }
    result = evaluate_cce_latency(
        tile_op, [CceInst(VInst.VBRCB, dtype=dtype, repeat=repeat, args=args)]
    )
    result.metadata.update({
        "model_status": "instruction_profile",
    })
    return result


__all__ = ["ascend_c_api_brcb"]


def _a5_brcb(tile_op, dtype, repeat, *, builder=None):
    # CANN 9.1 dav_3510 BrcbCommonImpl: one E2B load and block store per eight scalars.
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Brcb requires one UB source and destination")
    if repeat > 255:
        raise ValueError("A5 Brcb repeat_time must fit uint8")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    require_matching_ub_operands([src, dst], dtype, "Brcb")
    block = tile_op.attrs.get("dst_block_stride", 1)
    stride = tile_op.attrs.get("dst_repeat_stride", 8)
    if any(not isinstance(x, int) or isinstance(x, bool) or not 0 <= x <= 65535 for x in (block, stride)):
        raise ValueError("Brcb strides must be uint16")
    block = block or 1  # SDK explicitly interprets zero as one.
    source, target = tensor_value(src, dtype, "src", builder=builder), tensor_value(dst, dtype, "dst", builder=builder)
    source = builder.update_operand(source, shape=tuple([8]), storage_shape=tuple([prod(src.shape)]), offsets=tuple(['Brcb_repeat * 8']))
    target = builder.update_operand(target, shape=tuple([256 // dtype.size]), storage_shape=tuple([prod(dst.shape)]), offsets=tuple([f'Brcb_repeat * {stride * 32 // dtype.size}']))
    full = mask_value(dtype, "full_mask", builder=builder)
    vector = reg_value(dtype, "broadcast_vector", builder=builder)
    bits = dtype.size * 8
    body = [lower_reg_create_mask(full, dtype), VfLoopEntity(count=repeat, unroll=1, name="Brcb_repeat", body=[
        lower_source_instruction("Reg::LoadAlign", f"VLDS_DIST_E2B_B{bits}", src=[source], dst=[vector],
                                 config={"load_dist": f"DIST_E2B_B{bits}", "source_elements": 8},
                                 reason="E2B_distribution_not_supported_by_vfsimulator"),
        lower_source_instruction("Reg::StoreAlign", "VSSTB", src=[vector, full], dst=[target],
                                 config={"dst_block_stride": block, "dst_repeat_stride": stride},
                                 reason="block_store_geometry_requires_E2B_producer"),
    ])]
    if tile_op.context.evaluate_cce:
        raise NotImplementedError("A5 Brcb E2B distributed load/block store is not an executable VFSim program; VBRCB proxy removed")
    return evaluate_structured_segment(tile_op, api_name="Brcb", source_impl="BrcbCommonImpl",
        terminal=VInst.VPLACEHOLDER, dtype=dtype, count=repeat * 8, repeat=repeat,
        repeat_stride=8, body=body, config={"dst_block_stride": block, "dst_repeat_stride": stride}, builder=builder)
