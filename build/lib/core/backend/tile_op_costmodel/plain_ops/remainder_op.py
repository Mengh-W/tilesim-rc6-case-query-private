"""A2/A3 remainder source model."""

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


def remainder_a2a3_steps(tile_op):
    """Represent INT64 VMOD with the closest calibrated single VEC profile."""
    src = tile_op.i_operand[0]
    elements = shape_elements(src.shape)
    repeats = repeat_for_elements(tile_op.context.arc_config, DType.FP32, elements)
    return [intrinsic_step(
        "vmod INT64 (FP32 VDIV profile proxy)",
        VecOpType.VDIV,
        DType.FP32,
        repeats,
        "dynamic/floor_mod.py int64 branch",
    )]


@tile_op_handler(opcode=TileOpCode.REMAINDER, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_remainder_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    result = steps_to_latency(tile_op, remainder_a2a3_steps(tile_op))
    result.metadata["profile_proxy"] = "FP32 VDIV for uncalibrated INT64 VMOD"
    result.metadata["semantic_instruction"] = "VMOD"
    return result
