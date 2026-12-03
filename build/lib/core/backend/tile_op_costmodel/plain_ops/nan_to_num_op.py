"""CANN NanToNum compare/select instruction sequence."""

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


def nan_to_num_steps(tile_op):
    src = tile_op.i_operand[0]
    dtype = src.data_type_str
    elements = shape_elements(src.shape)
    arc = tile_op.context.arc_config
    source = "ops_legacy/dynamic/nan_to_num.py::nan_to_num_compute"
    steps = []
    work_dtype = DType.FP32 if dtype == DType.BF16 else dtype
    if dtype == DType.BF16:
        repeats = repeat_for_elements(arc, dtype, elements)
        steps += [intrinsic_step("Cast<bf16,float>", VecOpType.CONV_BF162F32, dtype, repeats, source), pipe_barrier(dtype, source)]
    if work_dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError(f"nan_to_num dtype {dtype} is unsupported by A2/A3 source")
    repeats = repeat_for_elements(arc, work_dtype, elements)
    for label in ("nan", "posinf", "neginf"):
        steps += [
            intrinsic_step(f"Compare({label})", VecOpType.CMPV_EQ, work_dtype, repeats, source),
            pipe_barrier(work_dtype, source),
            intrinsic_step(f"Select({label})", VecOpType.VSEL, work_dtype, repeats, source),
            pipe_barrier(work_dtype, source),
        ]
    if dtype == DType.BF16:
        steps += [intrinsic_step("Round<float,bf16>", VecOpType.CONV_F322BF16, work_dtype, repeats, source), pipe_barrier(work_dtype, source)]
    return steps


@tile_op_handler(opcode=TileOpCode.NAN_TO_NUM, op_type=[TileOpType.PLAIN, TileOpType.ASCEND_C_API])
def plain_nan_to_num(tile_op: TileOpEntity) -> TileOpLatency:
    return steps_to_latency(tile_op, nan_to_num_steps(tile_op))
