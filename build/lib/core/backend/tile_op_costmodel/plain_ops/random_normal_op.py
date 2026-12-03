"""Approximate A5 Box-Muller cost sequence for standard-normal generation."""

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


def random_normal_a5_steps(tile_op):
    out = tile_op.o_operand[0]
    elements = shape_elements(out.shape)
    # The source transforms pairs of FP32 uniform samples with Box-Muller.
    pair_elements = (elements + 1) // 2
    repeats = repeat_for_elements(tile_op.context.arc_config, DType.FP32, pair_elements)
    source = "arch35/stateless_random_normal_v2.h Box-Muller"
    return [
        intrinsic_step("Maxs(eps)", VecOpType.VMAXS, DType.FP32, repeats, source),
        intrinsic_step("Ln", VecOpType.LOG, DType.FP32, repeats, source),
        intrinsic_step("Muls(2*pi)", VecOpType.VMULS, DType.FP32, repeats, source),
        intrinsic_step("Muls(-2)", VecOpType.VMULS, DType.FP32, repeats, source),
        intrinsic_step("Sqrt", VecOpType.VSQRT, DType.FP32, repeats, source),
        # A5 Sin/Cos have no direct 910B3 fitted profile; VEXP is an explicit
        # same-pipeline transcendental proxy for each instruction.
        intrinsic_step("Cos (VEXP profile proxy)", VecOpType.VEXP, DType.FP32, repeats, source),
        intrinsic_step("Sin (VEXP profile proxy)", VecOpType.VEXP, DType.FP32, repeats, source),
        intrinsic_step("Mul radius*cos", VecOpType.VMUL, DType.FP32, repeats, source),
        intrinsic_step("Mul radius*sin", VecOpType.VMUL, DType.FP32, repeats, source),
    ]


@tile_op_handler(opcode=TileOpCode.RANDOM_NORMAL, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_random_normal(tile_op: TileOpEntity) -> TileOpLatency:
    result = steps_to_latency(tile_op, random_normal_a5_steps(tile_op))
    result.metadata.update({
        "semantic_algorithm": "Philox uniform generation plus Box-Muller normal transform",
        "profile_proxy": "VEXP profiles for A5 Cos/Sin on 910B3",
        "omitted_cost": "PhiloxRandom, Uint32ToFloat, dtype conversion, and data movement",
        "source_generation": "arch35 (A5); no arch32 source found",
    })
    return result
