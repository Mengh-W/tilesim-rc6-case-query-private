"""CANN FloorDiv INT64 SIMT source-shaped cost model."""

from core.backend.tile_op_costmodel.vector_steps import (
    intrinsic_step,
    pipe_barrier,
    repeat_for_elements,
    shape_elements,
    steps_to_latency,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType


def floor_divide_int64_steps(tile_op):
    """Model signed floor division including C/C++ truncation correction."""
    src = tile_op.i_operand[0]
    if src.data_type_str != DType.INT64:
        raise NotImplementedError(
            f"floor_divide direct model currently supports INT64, got {src.data_type_str}"
        )
    elements = shape_elements(src.shape)
    # The arch35 implementation is SIMT and has no fitted INT64 instruction
    # profile in TileSim. FP32 vector profiles preserve the source operation
    # sequence while providing a calibrated same-pipeline latency estimate.
    repeats = repeat_for_elements(tile_op.context.arc_config, DType.FP32, elements)
    source = "floor_div/arch35/floor_div_dag.h::FloorDivInt_1"
    sequence = [
        ("sign compare", VecOpType.VCMPV_NE),
        ("signed quotient", VecOpType.VDIV),
        ("divisor * quotient", VecOpType.VMUL),
        ("remainder", VecOpType.VSUB),
        ("remainder != 0", VecOpType.VCMPV_NE),
        ("negative non-exact quotient correction (VSUB profile)", VecOpType.VSUB),
    ]
    steps = []
    for name, intrinsic in sequence:
        steps += [
            intrinsic_step(name, intrinsic, DType.FP32, repeats, source),
            pipe_barrier(DType.FP32, source),
        ]
    return steps


@tile_op_handler(opcode=TileOpCode.FLOOR_DIVIDE, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_floor_divide(tile_op: TileOpEntity) -> TileOpLatency:
    result = steps_to_latency(tile_op, floor_divide_int64_steps(tile_op))
    result.metadata["semantic_algorithm"] = "signed floor quotient with negative remainder correction"
    result.metadata["profile_proxy"] = "FP32 VEC profiles for arch35 INT64 SIMT source steps"
    return result
