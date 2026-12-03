"""Source-shaped A2/A3 CANN reciprocal-square-root instruction sequence."""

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


def rsqrt_a2a3_steps(tile_op):
    src = tile_op.i_operand[0]
    dtype = src.data_type_str
    elements = shape_elements(src.shape)
    arc = tile_op.context.arc_config
    source = "dynamic/rsqrt.py::rsqrt_compute"
    steps = []

    if dtype == DType.FP16:
        repeats = repeat_for_elements(arc, DType.FP16, elements)
        steps.extend([
            intrinsic_step("Cast<half,float>", VecOpType.CONV_F162F32, DType.FP16, repeats, source),
            pipe_barrier(DType.FP16, source),
        ])
        profile_dtype = DType.FP32
    elif dtype == DType.BF16:
        # The legacy source executes BF16 directly, but TileSim has no BF16
        # VSQRT/VDIV calibration. Keep the source step count and use FP32 profiles.
        profile_dtype = DType.FP32
    elif dtype == DType.FP32:
        profile_dtype = DType.FP32
    else:
        raise NotImplementedError(f"rsqrt source model does not support {dtype}")

    repeats = repeat_for_elements(arc, profile_dtype, elements)
    steps.extend([
        intrinsic_step("Sqrt", VecOpType.VSQRT, profile_dtype, repeats, source),
        pipe_barrier(profile_dtype, source),
        intrinsic_step("Broadcast one", VecOpType.VECTOR_DUP, profile_dtype, repeats, source),
        pipe_barrier(profile_dtype, source),
        intrinsic_step("Div(one, sqrt)", VecOpType.VDIV, profile_dtype, repeats, source),
        pipe_barrier(profile_dtype, source),
    ])

    if dtype == DType.FP16:
        steps.extend([
            intrinsic_step("Cast<float,half>", VecOpType.CONV_F322F16, DType.FP32, repeats, source),
            pipe_barrier(DType.FP32, source),
        ])
    return steps


@tile_op_handler(opcode=TileOpCode.RSQRT, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_rsqrt_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    result = steps_to_latency(tile_op, rsqrt_a2a3_steps(tile_op))
    if tile_op.i_operand[0].data_type_str == DType.BF16:
        result.metadata["profile_proxy"] = "FP32 VSQRT/VECTOR_DUP/VDIV for uncalibrated BF16 path"
    return result
