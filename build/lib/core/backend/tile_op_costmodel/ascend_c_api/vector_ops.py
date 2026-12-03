# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Vector-pipeline Ascend C API TileOp costmodels.

This suite models reusable Ascend C VEC instruction paths as CCE vector
instruction sequences. One registered handler must remain VEC-only; copies on
MTE, cube compute and fixpipe writeback are separate TileOps.
"""

import math

from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreUnit, DType, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType

from core.backend.tile_op_costmodel.vector_steps import (
    intrinsic_step,
    repeat_for_elements,
    shape_elements,
    steps_to_latency,
)
from .softmax_steps import (
    aligned_broadcast_steps,
    broad_cast_last_steps,
    last_axis_brcb_binary_steps,
    reduce_last_nd_steps,
    softmax_brcb_sub_steps,
)


SIMPLE_VEC_OPS = {
    TileOpCode.ADD: VecOpType.VADD,
    TileOpCode.SUB: VecOpType.VSUB,
    TileOpCode.MUL: VecOpType.VMUL,
    # Source instruction is VAND; VMUL is the current uncalibrated latency
    # profile alias until a dedicated VAND micro-benchmark is available.
    TileOpCode.BITWISE_AND: VecOpType.VMUL,
    # Source instruction is VNOT; VABS is the current uncalibrated latency
    # profile alias until a dedicated VNOT micro-benchmark is available.
    TileOpCode.BITWISE_NOT: VecOpType.VABS,
    # Source instruction is VOR; VADD is the current uncalibrated latency
    # profile alias until a dedicated VOR micro-benchmark is available.
    TileOpCode.BITWISE_OR: VecOpType.VADD,
    TileOpCode.DIV: VecOpType.VDIV,
    TileOpCode.MAX: VecOpType.VMAX,
    TileOpCode.MIN: VecOpType.VMIN,
    TileOpCode.ADDS: VecOpType.VADDS,
    TileOpCode.SUBS: VecOpType.VADDS,
    TileOpCode.MULS: VecOpType.VMULS,
    TileOpCode.DIVS: VecOpType.VMULS,
    TileOpCode.MAXS: VecOpType.VMAXS,
    TileOpCode.MINS: VecOpType.VMINS,
    TileOpCode.EXP: VecOpType.VEXP,
    TileOpCode.RELU: VecOpType.RELU,
    TileOpCode.LOG: VecOpType.LOG,
    TileOpCode.SELECT: VecOpType.VSEL,
    TileOpCode.NOT_EQUAL: VecOpType.VCMPV_NE,
    TileOpCode.EQUAL: VecOpType.CMPV_EQ,
    TileOpCode.GREATER_EQUAL: VecOpType.VCMPV_GE,
    TileOpCode.TRANSPOSE: VecOpType.VTRANS,
}


@tile_op_handler(opcode=list(SIMPLE_VEC_OPS), op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_simple_vec(tile_op: TileOpEntity) -> TileOpLatency:
    from core.arch.names import ArchFamily
    if tile_op.context.arc_config.arch_family is ArchFamily.A5 and tile_op.opcode in {
        TileOpCode.BITWISE_AND, TileOpCode.BITWISE_OR, TileOpCode.BITWISE_NOT,
    }:
        from .bitwise import lower_a5_bitwise
        return lower_a5_bitwise(tile_op)
    if tile_op.opcode is TileOpCode.SUB and _is_last_axis_broadcast_binary(tile_op):
        src = tile_op.i_operand[0]
        src_m, src_k = _matrix_mk(src.shape)
        return steps_to_latency(
            tile_op,
            softmax_brcb_sub_steps(
                src_m=src_m,
                src_k=src_k,
                dtype=src.data_type_str,
            ),
        )
    if tile_op.opcode in {TileOpCode.ADD, TileOpCode.MUL, TileOpCode.BITWISE_AND, TileOpCode.BITWISE_OR, TileOpCode.DIV, TileOpCode.MAX} and _is_last_axis_broadcast_binary(tile_op):
        src = tile_op.i_operand[0]
        src_m, src_k = _matrix_mk(src.shape)
        intrinsic = SIMPLE_VEC_OPS[tile_op.opcode]
        return steps_to_latency(
            tile_op,
            last_axis_brcb_binary_steps(
                op_name=(
                    "VAND (VMUL profile proxy)" if tile_op.opcode is TileOpCode.BITWISE_AND
                    else "VOR (VADD profile proxy)" if tile_op.opcode is TileOpCode.BITWISE_OR
                    else intrinsic.value
                ),
                intrinsic=intrinsic,
                src_m=src_m,
                src_k=src_k,
                dtype=src.data_type_str,
            ),
        )

    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    dtype = input_tile.data_type_str
    intrinsic = SIMPLE_VEC_OPS[tile_op.opcode]
    elements = _compute_elements(tile_op)
    repeats = repeat_for_elements(arc_config, dtype, elements)
    if tile_op.opcode is TileOpCode.BITWISE_AND:
        step_name = "VAND (VMUL profile proxy)"
        source = "asc_and_impl.h"
    elif tile_op.opcode is TileOpCode.BITWISE_NOT:
        step_name = "VNOT (VABS profile proxy)"
        source = "asc_not_impl.h"
    elif tile_op.opcode is TileOpCode.BITWISE_OR:
        step_name = "VOR (VADD profile proxy)"
        source = "asc_or_impl.h"
    else:
        step_name = intrinsic.value
        source = None
    return steps_to_latency(
        tile_op,
        [intrinsic_step(
            step_name,
            intrinsic,
            dtype,
            repeats,
            source,
        )],
    )


@tile_op_handler(opcode=TileOpCode.VEC_DUP, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_vec_dup(tile_op: TileOpEntity) -> TileOpLatency:
    """Model AscendC ``Duplicate`` as one or more A2/A3 ``VDUP`` repeats."""
    output_tile = tile_op.o_operand[0]
    dtype = output_tile.data_type_str
    elements = shape_elements(output_tile.shape)
    repeats = repeat_for_elements(tile_op.context.arc_config, dtype, elements)
    return steps_to_latency(
        tile_op,
        [intrinsic_step("Duplicate", VecOpType.VECTOR_DUP, dtype, repeats, "Duplicate")],
    )


@tile_op_handler(opcode=TileOpCode.BROADCAST, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_broadcast(tile_op: TileOpEntity) -> TileOpLatency:
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    src_m, src_k = _matrix_mk(src.shape)
    _, dst_k = _matrix_mk(dst.shape)
    if src_k == 1 and dst_k >= 16:
        steps = aligned_broadcast_steps(src_m=src_m, dst_k=dst_k, dtype=src.data_type_str)
    else:
        steps = broad_cast_last_steps(src_m=src_m, dst_k=dst_k, dtype=src.data_type_str)
    return steps_to_latency(tile_op, steps)


@tile_op_handler(opcode=TileOpCode.CAST, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_cast(tile_op: TileOpEntity) -> TileOpLatency:
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    if src.buffer_type != dst.buffer_type:
        raise ValueError("ASCEND_C_API cast requires input and output in the same memory")
    if src.data_type_str == dst.data_type_str:
        return TileOpLatency(
            latency=0,
            unit_latency={},
            cycles=0,
            cce_list=[],
        )

    total_elements = shape_elements(src.shape)
    steps = []
    for intrinsic, instruction_dtype, workload_dtype in _cast_instruction_sequence(
        src.data_type_str,
        dst.data_type_str,
    ):
        repeats = repeat_for_elements(tile_op.context.arc_config, workload_dtype, total_elements)
        steps.append(intrinsic_step(
            intrinsic.value,
            intrinsic,
            instruction_dtype,
            repeats,
            "Cast",
        ))
    result = steps_to_latency(tile_op, steps)
    if src.data_type_str == DType.INT64:
        result.metadata["profile_proxy"] = (
            f"FP32 CONV_F322F16 profile for uncalibrated INT64->{dst.data_type_str.desc} CANN cast"
        )
    return result


@tile_op_handler(opcode=[TileOpCode.REDUCE_SUM, TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_MIN],
                 op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_reduce_last_dim(tile_op: TileOpEntity) -> TileOpLatency:
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0] if tile_op.o_operand else src
    src_m, src_k = _matrix_mk(src.shape)
    _, dst_k = _matrix_mk(dst.shape)
    steps = reduce_last_nd_steps(
        opcode=tile_op.opcode,
        src_m=src_m,
        src_k=src_k,
        dst_k=dst_k,
        dtype=src.data_type_str,
        emit_broadcast=dst_k > 1,
    )
    return steps_to_latency(tile_op, steps)


def _compute_elements(tile_op: TileOpEntity) -> int:
    if tile_op.o_operand:
        if tile_op.opcode in {TileOpCode.ADD, TileOpCode.BITWISE_AND, TileOpCode.BITWISE_OR, TileOpCode.DIV, TileOpCode.SELECT, TileOpCode.TRANSPOSE}:
            return shape_elements(tile_op.o_operand[0].shape)
    return shape_elements(tile_op.i_operand[0].shape)


def _matrix_mk(shape) -> tuple[int, int]:
    dims = [int(v) for v in shape]
    if not dims:
        return 1, 1
    if len(dims) == 1:
        return 1, dims[0]
    return int(math.prod(dims[:-1])), int(dims[-1])


def _is_last_axis_broadcast_binary(tile_op: TileOpEntity) -> bool:
    if len(tile_op.i_operand) < 2:
        return False
    lhs, rhs = tile_op.i_operand[:2]
    if len(lhs.shape) < 2 or len(rhs.shape) < 2:
        return False
    lhs_m, lhs_k = _matrix_mk(lhs.shape)
    rhs_m, rhs_k = _matrix_mk(rhs.shape)
    return lhs_m == rhs_m and lhs_k > 1 and rhs_k == 1


def _cast_instruction_sequence(src_dtype: DType, dst_dtype: DType) -> list[tuple[VecOpType, DType, DType]]:
    """Ascend C Cast-like conversion sequence as VEC-only CCE steps.

    Tuple fields are: (intrinsic, instruction dtype, workload dtype). The
    workload dtype controls repeat calculation for instructions such as dequant.
    """

    if src_dtype == DType.FP32:
        if dst_dtype == DType.FP16:
            return [(VecOpType.CONV_F322F16, DType.FP32, DType.FP32)]
        if dst_dtype == DType.BF16:
            return [(VecOpType.CONV_F322BF16, DType.FP32, DType.FP32)]
        if dst_dtype == DType.INT32:
            return [(VecOpType.CONV_F322S32R, DType.FP32, DType.FP32)]
        if dst_dtype == DType.INT8:
            return [
                (VecOpType.CONV_F322F16, DType.FP32, DType.FP32),
                (VecOpType.CONV_F162S8R, DType.FP16, DType.FP16),
            ]
    if src_dtype == DType.FP16:
        if dst_dtype == DType.FP32:
            return [(VecOpType.CONV_F162F32, DType.FP16, DType.FP16)]
        if dst_dtype == DType.BF16:
            return [
                (VecOpType.CONV_F162F32, DType.FP16, DType.FP16),
                (VecOpType.CONV_F322BF16, DType.FP32, DType.FP32),
            ]
        if dst_dtype == DType.INT32:
            return [
                (VecOpType.CONV_F162F32, DType.FP16, DType.FP16),
                (VecOpType.CONV_F322S32R, DType.FP32, DType.FP32),
            ]
        if dst_dtype == DType.INT8:
            return [(VecOpType.CONV_F162S8R, DType.FP16, DType.FP16)]
    if src_dtype == DType.BF16:
        if dst_dtype == DType.FP32:
            return [(VecOpType.CONV_BF162F32, DType.BF16, DType.BF16)]
        if dst_dtype == DType.FP16:
            return [
                (VecOpType.CONV_BF162F32, DType.BF16, DType.BF16),
                (VecOpType.CONV_F322F16, DType.FP32, DType.FP32),
            ]
        if dst_dtype == DType.INT32:
            return [
                (VecOpType.CONV_BF162F32, DType.BF16, DType.BF16),
                (VecOpType.CONV_F322S32R, DType.FP32, DType.FP32),
            ]
    if src_dtype == DType.INT32:
        if dst_dtype == DType.FP32:
            return [(VecOpType.CONV_S322F32, DType.INT32, DType.INT32)]
        if dst_dtype == DType.FP16:
            return [
                (VecOpType.CONV_S322F32, DType.INT32, DType.INT32),
                (VecOpType.CONV_F322F16, DType.FP32, DType.FP32),
            ]
        if dst_dtype == DType.BF16:
            return [
                (VecOpType.CONV_S322F32, DType.INT32, DType.INT32),
                (VecOpType.CONV_F322BF16, DType.FP32, DType.FP32),
            ]
    if src_dtype == DType.INT8:
        dequant = (VecOpType.CONV_DEQ, DType.FP16, DType.INT8)
        if dst_dtype == DType.FP16:
            return [dequant]
        if dst_dtype == DType.FP32:
            return [dequant, (VecOpType.CONV_F162F32, DType.FP16, DType.FP16)]
    if src_dtype == DType.INT64 and dst_dtype in {
        DType.FP16, DType.FP32, DType.BF16, DType.INT32,
    }:
        return [(VecOpType.CONV_F322F16, DType.FP32, DType.INT64)]
    raise NotImplementedError(f"cast from {src_dtype} to {dst_dtype} has no ASCEND_C_API costmodel")


def _ensure_vec_only(latency: TileOpLatency) -> TileOpLatency:
    units = set(latency.unit_latency)
    if not units.issubset({CoreUnit.VEC}):
        raise ValueError(f"ASCEND_C_API vector model must be VEC-only, got {sorted(str(unit) for unit in units)}")
    return latency


__all__ = [
    "ascend_c_api_broadcast",
    "ascend_c_api_cast",
    "ascend_c_api_reduce_last_dim",
    "ascend_c_api_simple_vec",
]
