# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""A2/A3 source-shaped model for elementwise absolute value."""

from core.backend.tile_op_costmodel.vector_steps import (
    intrinsic_step,
    repeat_for_elements,
    shape_elements,
    steps_to_latency,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType


def abs_a2a3_steps(tile_op):
    """Lower Abs like CANN: VABS when supported, otherwise VNOT/VADDS/VMAX."""
    src = tile_op.i_operand[0]
    elements = shape_elements(src.shape)
    source = "ops_legacy/dynamic/abs.py:abs_compute"
    if src.data_type_str in {DType.FP16, DType.FP32}:
        repeats = repeat_for_elements(tile_op.context.arc_config, src.data_type_str, elements)
        return [intrinsic_step("VABS", VecOpType.VABS, src.data_type_str, repeats, source)]

    if src.data_type_str == DType.BF16:
        repeats = repeat_for_elements(tile_op.context.arc_config, DType.BF16, elements)
        return [intrinsic_step(
            "VABS BF16 (FP32 profile proxy)", VecOpType.VABS, DType.FP32, repeats, source,
        )]

    if src.data_type_str not in {DType.INT32, DType.INT64}:
        raise ValueError(f"A2/A3 Abs does not support {src.data_type_str.desc}")

    # CANN implements unsupported integer VABS as max(x, ~x + 1).  The 910B3
    # profile has no INT64 rows for these instructions, so use their calibrated
    # FP32 same-pipeline profiles while retaining INT64-width repeat accounting.
    repeats = repeat_for_elements(tile_op.context.arc_config, src.data_type_str, elements)
    return [
        intrinsic_step("VNOT (FP32 VABS profile proxy)", VecOpType.VABS, DType.FP32, repeats, source),
        intrinsic_step("VADDS +1 (FP32 profile proxy)", VecOpType.VADDS, DType.FP32, repeats, source),
        intrinsic_step("VMAX (FP32 profile proxy)", VecOpType.VMAX, DType.FP32, repeats, source),
    ]


@tile_op_handler(opcode=TileOpCode.ABS, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_abs_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    result = steps_to_latency(tile_op, abs_a2a3_steps(tile_op))
    dtype = tile_op.i_operand[0].data_type_str
    if dtype in {DType.INT32, DType.INT64}:
        result.metadata["profile_proxy"] = f"FP32 VABS/VADDS/VMAX profiles with {dtype.desc} repeat width"
        result.metadata["semantic_instruction"] = "VNOT -> VADDS(1) -> VMAX"
    elif dtype == DType.BF16:
        result.metadata["profile_proxy"] = "FP32 VABS profile with BF16 repeat width"
        result.metadata["semantic_instruction"] = "VABS"
    return result
