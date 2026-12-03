# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""A2/A3 PLAIN costmodel for eye."""

from core.backend.tile_op_costmodel.vector_steps import (
    intrinsic_step, repeat_for_elements, shape_elements, steps_to_latency,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(opcode=TileOpCode.EYE, op_type=TileOpType.PLAIN)
def plain_eye_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    elements = shape_elements(out.shape)
    dtype = out.data_type_str
    profile_dtype = dtype if dtype in {DType.FP16, DType.FP32} else DType.FP32
    repeats = repeat_for_elements(tile_op.context.arc_config, dtype, elements)
    source = "ops_legacy/dynamic/eye.py::Eye"
    result = steps_to_latency(tile_op, [
        intrinsic_step("zero-fill (VECTOR_DUP profile)", VecOpType.VECTOR_DUP, profile_dtype, repeats, source),
    ])
    result.metadata["semantic_instruction"] = "zero-fill plus scalar diagonal writes"
    result.metadata["omitted_cost"] = "diagonal scalar stores and GM/UB data movement"
    if profile_dtype != dtype:
        result.metadata["profile_proxy"] = f"FP32 VECTOR_DUP profile with {dtype.desc} repeat width"
    return result
