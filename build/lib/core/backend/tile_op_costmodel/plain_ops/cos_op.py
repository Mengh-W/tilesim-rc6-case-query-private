"""Source-shaped A2/A3 Ascend C cosine instruction sequence."""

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


# ``cos_common_impl.h`` computes FP32 cosine with range reduction, sign
# reconstruction and a Horner polynomial.  Cast<float, float, RINT/FLOOR> has
# no dedicated fitted profile in TileSim, matching the existing ROUND model by
# using VADD solely as an explicit latency proxy.
COS_FP32_SEQUENCE = (
    ("Muls(x, inv_pi)", VecOpType.VMULS),
    ("Adds(round, 0.5)", VecOpType.VADDS),
    ("CosCast(CAST_RINT) (VADD profile proxy)", VecOpType.VADD),
    ("Muls(k, pi_0)", VecOpType.VMULS),
    ("Sub(x, k*pi_0)", VecOpType.VSUB),
    ("Muls(k, pi_1)", VecOpType.VMULS),
    ("Sub(x, k*pi_1)", VecOpType.VSUB),
    ("Adds(x, pi/2)", VecOpType.VADDS),
    ("Muls(k, pi_2)", VecOpType.VMULS),
    ("Sub(x, k*pi_2)", VecOpType.VSUB),
    ("Muls(k, pi_3)", VecOpType.VMULS),
    ("Sub(x, k*pi_3)", VecOpType.VSUB),
    ("Muls(k, pi_4)", VecOpType.VMULS),
    ("Sub(x, k*pi_4)", VecOpType.VSUB),
    ("Adds(x, residual)", VecOpType.VADDS),
    ("Mul(x, x)", VecOpType.VMUL),
    ("Muls(k, 0.5)", VecOpType.VMULS),
    ("CosCast(CAST_FLOOR) (VADD profile proxy)", VecOpType.VADD),
    ("Muls(floor(k/2), 4)", VecOpType.VMULS),
    ("Muls(k, -2)", VecOpType.VMULS),
    ("Add(sign terms)", VecOpType.VADD),
    ("Adds(sign, 1)", VecOpType.VADDS),
    ("Muls(x2, R0)", VecOpType.VMULS),
    ("Adds(poly, R1)", VecOpType.VADDS),
    ("Mul(poly, x2)", VecOpType.VMUL),
    ("Adds(poly, R2)", VecOpType.VADDS),
    ("Mul(poly, x2)", VecOpType.VMUL),
    ("Adds(poly, R3)", VecOpType.VADDS),
    ("Mul(poly, x2)", VecOpType.VMUL),
    ("Adds(poly, 1)", VecOpType.VADDS),
    ("Mul(poly, x)", VecOpType.VMUL),
    ("Mul(poly, sign)", VecOpType.VMUL),
    ("Mins(result, 1)", VecOpType.VMINS),
    ("Maxs(result, -1)", VecOpType.VMAXS),
)


def cos_a2a3_steps(tile_op: TileOpEntity):
    """Build the arch32 ``CosImpl`` VEC sequence for one TileOp."""

    src = tile_op.i_operand[0]
    elements = shape_elements(src.shape)
    arc_config = tile_op.context.arc_config
    steps = []

    if src.data_type_str == DType.FP16:
        repeats = repeat_for_elements(arc_config, DType.FP16, elements)
        steps.extend([
            intrinsic_step("Cast<half,float>", VecOpType.CONV_F162F32, DType.FP16, repeats, "CosCompute<half>"),
            pipe_barrier(DType.FP16, "CosCompute<half>"),
        ])
    elif src.data_type_str == DType.BF16:
        repeats = repeat_for_elements(arc_config, DType.BF16, elements)
        steps.extend([
            intrinsic_step("Cast<bfloat16,float>", VecOpType.CONV_BF162F32, DType.BF16, repeats, "CosCompute<bf16> proxy"),
            pipe_barrier(DType.BF16, "CosCompute<bf16> proxy"),
        ])

    fp32_repeats = repeat_for_elements(arc_config, DType.FP32, elements)
    for name, intrinsic in COS_FP32_SEQUENCE:
        steps.append(intrinsic_step(name, intrinsic, DType.FP32, fp32_repeats, "cos_common_impl.h"))
        steps.append(pipe_barrier(DType.FP32, "cos_common_impl.h"))

    if src.data_type_str == DType.FP16:
        steps.extend([
            intrinsic_step("Cast<float,half>", VecOpType.CONV_F322F16, DType.FP32, fp32_repeats, "CosCompute<half>"),
            pipe_barrier(DType.FP32, "CosCompute<half>"),
        ])
    elif src.data_type_str == DType.BF16:
        steps.extend([
            intrinsic_step("Cast<float,bfloat16>", VecOpType.CONV_F322BF16, DType.FP32, fp32_repeats, "CosCompute<bf16> proxy"),
            pipe_barrier(DType.FP32, "CosCompute<bf16> proxy"),
        ])

    return steps


@tile_op_handler(opcode=TileOpCode.COS, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_cos_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    return steps_to_latency(tile_op, cos_a2a3_steps(tile_op))
