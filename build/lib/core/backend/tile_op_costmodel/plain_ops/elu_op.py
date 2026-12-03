"""Source-shaped A2/A3 CANN ELU instruction sequence."""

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


ELU_FP32_SEQUENCE = (
    ("Mins(x, 0)", VecOpType.VMINS),
    ("Muls(negative, input_scale)", VecOpType.VMULS),
    ("Maxs(x, 0)", VecOpType.VMAXS),
    ("Exp(negative)", VecOpType.VEXP),
    ("Adds(exp, -1)", VecOpType.VADDS),
    ("Axpy(positive, exp_minus_one, alpha)", VecOpType.AXPY),
    ("Muls(result, scale)", VecOpType.VMULS),
)


def elu_a2a3_steps(tile_op: TileOpEntity):
    """Build the CANN ``_elu_computer_precision`` VEC sequence."""
    src = tile_op.i_operand[0]
    elements = shape_elements(src.shape)
    arc_config = tile_op.context.arc_config
    steps = []
    source = "ops_legacy/elu.py::_elu_computer_precision"

    if src.data_type_str == DType.FP16:
        repeats = repeat_for_elements(arc_config, DType.FP16, elements)
        steps.extend([
            intrinsic_step("Cast<half,float>", VecOpType.CONV_F162F32, DType.FP16, repeats, source),
            pipe_barrier(DType.FP16, source),
        ])
    elif src.data_type_str == DType.BF16:
        repeats = repeat_for_elements(arc_config, DType.BF16, elements)
        steps.extend([
            intrinsic_step(
                "Cast<bfloat16,float> (A2/A3 profile proxy)",
                VecOpType.CONV_BF162F32, DType.BF16, repeats, source,
            ),
            pipe_barrier(DType.BF16, source),
        ])
    elif src.data_type_str != DType.FP32:
        raise NotImplementedError(
            f"ELU for dtype {src.data_type_str} has no A2/A3 source costmodel"
        )

    fp32_repeats = repeat_for_elements(arc_config, DType.FP32, elements)
    for name, intrinsic in ELU_FP32_SEQUENCE:
        steps.extend([
            intrinsic_step(name, intrinsic, DType.FP32, fp32_repeats, source),
            pipe_barrier(DType.FP32, source),
        ])

    if src.data_type_str == DType.FP16:
        steps.extend([
            intrinsic_step("Cast<float,half>", VecOpType.CONV_F322F16, DType.FP32, fp32_repeats, source),
            pipe_barrier(DType.FP32, source),
        ])
    elif src.data_type_str == DType.BF16:
        steps.extend([
            intrinsic_step(
                "Cast<float,bfloat16> (A2/A3 profile proxy)",
                VecOpType.CONV_F322BF16, DType.FP32, fp32_repeats, source,
            ),
            pipe_barrier(DType.FP32, source),
        ])
    return steps


@tile_op_handler(opcode=TileOpCode.ELU, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_elu_a2a3(tile_op: TileOpEntity) -> TileOpLatency:
    return steps_to_latency(tile_op, elu_a2a3_steps(tile_op))
