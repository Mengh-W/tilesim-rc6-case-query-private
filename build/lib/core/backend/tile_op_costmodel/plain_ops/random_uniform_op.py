"""Approximate continuous-uniform range transform cost sequence."""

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


def random_uniform_steps(tile_op):
    elements = shape_elements(tile_op.o_operand[0].shape)
    repeats = repeat_for_elements(tile_op.context.arc_config, DType.FP32, elements)
    source = "continuous uniform: from + (to-from) * U; RNG source unavailable"
    return [
        intrinsic_step("Muls(to-from)", VecOpType.VMULS, DType.FP32, repeats, source),
        intrinsic_step("Adds(from)", VecOpType.VADDS, DType.FP32, repeats, source),
    ]


def annotate_random_uniform(result):
    result.metadata.update({
        "semantic_algorithm": "Philox uniform generation followed by from + (to-from) * U",
        "modeled_cost": "FP32 range scaling with VMULS and VADDS",
        "omitted_cost": "PhiloxRandom, Uint32ToFloat, dtype conversion, data movement, and in-place alias bookkeeping",
        "source_generation": "no local arch32/arch35 uniform kernel source found; PyTorch uniform_ interface semantics",
    })
    return result


@tile_op_handler(opcode=TileOpCode.RANDOM_UNIFORM, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_random_uniform(tile_op: TileOpEntity) -> TileOpLatency:
    return annotate_random_uniform(steps_to_latency(tile_op, random_uniform_steps(tile_op)))
