"""Source-shaped A2/A3 CANN high-performance sine instruction sequence."""

from core.backend.tile_op_costmodel.vector_steps import (
    intrinsic_step, pipe_barrier, repeat_for_elements, shape_elements,
    steps_to_latency,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType


# dynamic/sin.py::sin_compute_v3 followed by compute_fixed. ROUND/FLOOR casts
# use VADD as the repository's explicit uncalibrated cast-profile proxy.
SIN_V3_FP32_SEQUENCE = (
    ("Muls(x, inv_2pi)", VecOpType.VMULS),
    ("Muls(k, 1/2048)", VecOpType.VMULS),
    ("Round(k) (VADD profile proxy)", VecOpType.VADD),
    ("Round(k/2048) (VADD profile proxy)", VecOpType.VADD),
    ("Muls(round0, 2048)", VecOpType.VMULS),
    ("Sub(round, round0)", VecOpType.VSUB),
    ("Muls(k0, pi_0)", VecOpType.VMULS), ("Sub range pi_0 k0", VecOpType.VSUB),
    ("Muls(k1, pi_0)", VecOpType.VMULS), ("Sub range pi_0 k1", VecOpType.VSUB),
    ("Muls(k0, pi_1)", VecOpType.VMULS), ("Sub range pi_1 k0", VecOpType.VSUB),
    ("Muls(k1, pi_1)", VecOpType.VMULS), ("Sub range pi_1 k1", VecOpType.VSUB),
    ("Muls(k0, pi_2)", VecOpType.VMULS), ("Sub range pi_2 k0", VecOpType.VSUB),
    ("Muls(k1, pi_2)", VecOpType.VMULS), ("Sub range pi_2 k1", VecOpType.VSUB),
    ("Muls(k0, pi_3)", VecOpType.VMULS), ("Sub range pi_3 k0", VecOpType.VSUB),
    ("Muls(k1, pi_3)", VecOpType.VMULS), ("Sub range pi_3 k1", VecOpType.VSUB),
    ("Mul(x, x)", VecOpType.VMUL),
    ("Muls(k, 0.5)", VecOpType.VMULS),
    ("Floor(k/2) (VADD profile proxy)", VecOpType.VADD),
    ("Muls(floor, 4)", VecOpType.VMULS),
    ("Muls(k, -2)", VecOpType.VMULS),
    ("Add sign terms", VecOpType.VADD),
    ("Adds(sign, 1)", VecOpType.VADDS),
    ("Muls(poly, c4)", VecOpType.VMULS),
    ("Adds(poly, c3)", VecOpType.VADDS),
    ("Mul(poly, x2)", VecOpType.VMUL),
    ("Adds(poly, c2)", VecOpType.VADDS),
    ("Mul(poly, x2)", VecOpType.VMUL),
    ("Adds(poly, c1)", VecOpType.VADDS),
    ("Mul(poly, x2)", VecOpType.VMUL),
    ("Adds(poly, 1)", VecOpType.VADDS),
    ("Mul(poly, x)", VecOpType.VMUL),
    ("Mul(result, sign)", VecOpType.VMUL),
    ("Mins(result, 1)", VecOpType.VMINS),
    ("Maxs(result, -1)", VecOpType.VMAXS),
)


def sin_a2a3_steps(tile_op):
    src = tile_op.i_operand[0]
    dtype = src.data_type_str
    elements = shape_elements(src.shape)
    arc = tile_op.context.arc_config
    source = "dynamic/sin.py::sin_compute_v3"
    steps = []
    if dtype == DType.FP16:
        repeats = repeat_for_elements(arc, DType.FP16, elements)
        steps.extend([
            intrinsic_step("Cast<half,float>", VecOpType.CONV_F162F32, DType.FP16, repeats, source),
            pipe_barrier(DType.FP16, source),
        ])
    elif dtype not in {DType.FP32, DType.BF16}:
        raise NotImplementedError(f"sin source model does not support {dtype}")

    # BF16 keeps the source step count with FP32 arithmetic profiles because
    # the current performance table has no BF16 polynomial calibration.
    repeats = repeat_for_elements(arc, DType.FP32, elements)
    for name, intrinsic in SIN_V3_FP32_SEQUENCE:
        steps.extend([
            intrinsic_step(name, intrinsic, DType.FP32, repeats, source),
            pipe_barrier(DType.FP32, source),
        ])
    if dtype == DType.FP16:
        steps.extend([
            intrinsic_step("Cast<float,half>", VecOpType.CONV_F322F16, DType.FP32, repeats, source),
            pipe_barrier(DType.FP32, source),
        ])
    return steps


@tile_op_handler(opcode=TileOpCode.SIN, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_sin_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    result = steps_to_latency(tile_op, sin_a2a3_steps(tile_op))
    if tile_op.i_operand[0].data_type_str == DType.BF16:
        result.metadata["profile_proxy"] = "FP32 profiles at source v3 step count for BF16"
    return result
