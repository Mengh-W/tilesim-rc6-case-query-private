# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

from core.common.entity import VecOpType, CycleType, DType, CoreUnit
from core.common.log_format import logging
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler, TileOpType, TileOpCode
from core.backend.tile_op_costmodel.plain_ops.vec_overhead import (
    estimate_tiles_per_core as _estimate_tiles_per_core,
    tile_overhead_cycles as _tile_overhead_cycles,
)

logger = logging.getLogger(__name__)

tile_op_to_inst = {
    TileOpCode.ADD: VecOpType.VADD,
    TileOpCode.SUB: VecOpType.VSUB,
    TileOpCode.RSUBS: VecOpType.VSUBS,
    TileOpCode.MUL: VecOpType.VMUL,
    TileOpCode.DIV: VecOpType.VDIV,
    TileOpCode.MAX: VecOpType.VMAX,
    TileOpCode.MIN: VecOpType.VMIN,
    TileOpCode.ADDS: VecOpType.VADDS,
    TileOpCode.SUBS: VecOpType.VSUBS,
    TileOpCode.MULS: VecOpType.VMULS,
    TileOpCode.DIVS: VecOpType.VDIVS,
    TileOpCode.MAXS: VecOpType.VMAXS,
    TileOpCode.MINS: VecOpType.VMINS,
    TileOpCode.ABS: VecOpType.VABS,
    TileOpCode.EXP: VecOpType.VEXP,
    TileOpCode.SQRT: VecOpType.VSQRT,
    TileOpCode.RSQRT: VecOpType.VSQRT,
    TileOpCode.RELU: VecOpType.RELU,
    TileOpCode.BROADCAST: VecOpType.VBRCB,
    TileOpCode.TILE: VecOpType.VBRCB,
    TileOpCode.SELECT: VecOpType.VSEL,
    TileOpCode.NOT_EQUAL: VecOpType.VCMPV_NE,
    TileOpCode.GREATER_EQUAL: VecOpType.VCMPV_GE,
    TileOpCode.LESS: VecOpType.VCMPV_GE,
    TileOpCode.EQUAL: VecOpType.CMPV_EQ,
    TileOpCode.LOG: VecOpType.LOG,
    TileOpCode.TRANSPOSE: VecOpType.VTRANS,
}


@tile_op_handler(opcode=[TileOpCode.ADD, TileOpCode.SUB, TileOpCode.RSUBS, TileOpCode.MUL, TileOpCode.DIV,
                         TileOpCode.MAX, TileOpCode.MIN,
                         TileOpCode.ABS, TileOpCode.EXP, TileOpCode.SQRT, TileOpCode.RSQRT, TileOpCode.RELU,
                         TileOpCode.LOG,
                         TileOpCode.MULS, TileOpCode.ADDS, TileOpCode.SUBS, TileOpCode.DIVS, TileOpCode.MAXS,
                         TileOpCode.MINS, TileOpCode.BROADCAST, TileOpCode.TILE, TileOpCode.SELECT,
                         TileOpCode.NOT_EQUAL,
                         TileOpCode.EQUAL, TileOpCode.GREATER_EQUAL, TileOpCode.LESS, TileOpCode.TRANSPOSE,
                         ],
                 op_type=TileOpType.PLAIN)
def plain_simple_op_based_on_cce(tile_op: TileOpEntity) -> TileOpLatency:
    arc_config = tile_op.context.arc_config
    # 基础指令，可以直接关联cce名称
    vec_inst = tile_op_to_inst.get(tile_op.opcode)
    if vec_inst is None:
        raise KeyError(f"tile_op {tile_op.opcode} is not supported in plain_simple_op_based_on_cce now")

    input_tile = tile_op.i_operand[0]
    # Elementwise ops execute over the produced tensor.  Using the first input
    # underestimates broadcast forms such as bias + x or gamma * normalized_x.
    workload_tile = tile_op.o_operand[0]
    # SELECT has a bool/predicate condition as its first input, but the vector
    # select datapath is sized by the selected data/output dtype.
    input_d_type = workload_tile.data_type_str if tile_op.opcode == TileOpCode.SELECT else input_tile.data_type_str
    repeats = math.ceil(
        math.prod(workload_tile.shape) * input_d_type.size / arc_config.vec_config.vec_size_single_repeat[input_d_type])
    cycles = arc_config.lookup_vec_cycle(vec_inst, input_d_type, CycleType.COMPUTING_CYCLES)

    cycles *= repeats

    cycles += _tile_overhead_cycles(tile_op, vec_inst, input_d_type)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=[TileOpCode.REDUCE_SUM, TileOpCode.REDUCE_MAX, TileOpCode.REDUCE_MIN], op_type=TileOpType.PLAIN)
def plain_reduce_op_based_on_cce(tile_op: TileOpEntity) -> TileOpLatency:
    arc_config = tile_op.context.arc_config

    # 基础指令，可以直接关联cce名称
    input_tile = tile_op.i_operand[0]
    input_d_type = input_tile.data_type_str

    if tile_op.opcode == TileOpCode.REDUCE_SUM:
        basic_op = VecOpType.VADD
        reduce_op = VecOpType.VCGADD
    elif tile_op.opcode == TileOpCode.REDUCE_MAX:
        basic_op = VecOpType.VMAX
        reduce_op = VecOpType.VCGMAX
    elif tile_op.opcode == TileOpCode.REDUCE_MIN:
        basic_op = VecOpType.VMIN
        reduce_op = VecOpType.VCGMAX
    else:
        raise Exception(f"not support opcode {tile_op.opcode.name}")

    # 一次repeat执行多少元素
    elements_single_repeat = arc_config.vec_config.vec_size_single_repeat[input_d_type] / input_d_type.size
    independent_reductions = 1
    reduce_length = math.prod(input_tile.shape)
    if tile_op.config and tile_op.config.get("independent_reductions", False):
        reduce_axis = tile_op.config.get("reduce_axis")
        if not isinstance(reduce_axis, int):
            raise ValueError("independent reductions require an integer reduce_axis")
        reduce_axis %= len(input_tile.shape)
        reduce_length = input_tile.shape[reduce_axis]
        independent_reductions = math.prod(input_tile.shape) // reduce_length

    repeats = math.ceil(reduce_length / elements_single_repeat)

    cycles = 0
    compute_cycle_reduce = arc_config.lookup_vec_cycle(reduce_op, input_d_type, CycleType.COMPUTING_CYCLES)
    # 不需要基础操作
    if repeats == 1:
        cycles += compute_cycle_reduce * independent_reductions
        if tile_op.context.barrier:
            cycles += (
                arc_config.lookup_vec_cycle(reduce_op, input_d_type, CycleType.INTERVAL_CYCLES)
                * _estimate_tiles_per_core(tile_op)
                * max(1, tile_op.context.core_num)
            )
    else:
        basic_repeat = 0
        loop = 0
        if tile_op.context.barrier:
            loop = _estimate_tiles_per_core(tile_op) * max(1, tile_op.context.core_num)
        reduce_levels = 0
        while repeats > 1:
            reduce_levels += 1
            basic_repeat += repeats - 1
            repeats = math.ceil(repeats / elements_single_repeat)
        loop += reduce_levels * independent_reductions
        compute_cycle_basic = arc_config.lookup_vec_cycle(basic_op, input_d_type, CycleType.COMPUTING_CYCLES)
        interval_basic_cycle = arc_config.lookup_vec_cycle(basic_op, input_d_type, CycleType.INTERVAL_CYCLES)
        interval_cycle_reduce = arc_config.lookup_vec_cycle(reduce_op, input_d_type, CycleType.INTERVAL_CYCLES)

        # 基础操作的计算时间
        cycles += basic_repeat * compute_cycle_basic * independent_reductions
        # 每轮内部可以进行并行，但是两轮之间需要同步
        cycles += loop * interval_basic_cycle
        # 最后一轮的reduce操作
        cycles += (compute_cycle_reduce + interval_cycle_reduce) * independent_reductions
    if tile_op.context.include_head:
        cycles += (
            arc_config.lookup_vec_cycle(reduce_op, input_d_type, CycleType.HEAD_CYCLES)
            * max(1, tile_op.context.core_num)
        )
    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.RANGE, op_type=TileOpType.PLAIN)
def plain_range(tile_op: TileOpEntity) -> TileOpLatency:
    """Model range generation as one vector pass over the output tensor."""
    arc_config = tile_op.context.arc_config
    output_tile = tile_op.o_operand[0]
    output_dtype = output_tile.data_type_str
    repeats = math.ceil(
        math.prod(output_tile.shape) * output_dtype.size /
        arc_config.vec_config.vec_size_single_repeat[output_dtype]
    )
    cycles = arc_config.lookup_vec_cycle(VecOpType.VADDS, output_dtype, CycleType.COMPUTING_CYCLES) * repeats

    cycles += _tile_overhead_cycles(tile_op, VecOpType.VADDS, output_dtype)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.RANDOM_UNIFORM, op_type=TileOpType.PLAIN)
def plain_random_uniform(tile_op: TileOpEntity) -> TileOpLatency:
    """Model ideal random generation throughput as one vector pass over the output."""
    arc_config = tile_op.context.arc_config
    output_tile = tile_op.o_operand[0]
    output_dtype = output_tile.data_type_str
    repeats = math.ceil(
        math.prod(output_tile.shape) * output_dtype.size /
        arc_config.vec_config.vec_size_single_repeat[output_dtype]
    )
    cycles = arc_config.lookup_vec_cycle(VecOpType.VADDS, output_dtype, CycleType.COMPUTING_CYCLES) * repeats

    cycles += _tile_overhead_cycles(tile_op, VecOpType.VADDS, output_dtype)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=[TileOpCode.BITSORT, TileOpCode.TOPK, TileOpCode.SORT_INDICES], op_type=TileOpType.PLAIN)
def plain_bitsort(tile_op: TileOpEntity) -> TileOpLatency:
    """Model topk/sort as 32-element bitonic sorts followed by merge stages."""
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    input_dtype = input_tile.data_type_str
    sort_size = input_tile.shape[-1] if input_tile.shape else 1
    row_count = math.prod(input_tile.shape[:-1]) if len(input_tile.shape) > 1 else 1

    blocks_per_row = math.ceil(sort_size / 32)
    merge_stages = math.ceil(math.log(blocks_per_row, 4)) if blocks_per_row > 1 else 0
    bit_sort_cycles = arc_config.lookup_vec_cycle(VecOpType.VBS32, input_dtype, CycleType.COMPUTING_CYCLES)
    merge_cycles = arc_config.lookup_vec_cycle(VecOpType.VMS4V2, input_dtype, CycleType.COMPUTING_CYCLES)
    cycles = row_count * blocks_per_row * (bit_sort_cycles + merge_stages * merge_cycles)

    cycles += _tile_overhead_cycles(tile_op, VecOpType.VMS4V2, input_dtype)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.VEC_DUP, op_type=TileOpType.PLAIN)
def plain_vec_dup(tile_op: TileOpEntity) -> TileOpLatency:
    """Model vector duplicate as filling the output tensor with one scalar value."""
    arc_config = tile_op.context.arc_config
    output_tile = tile_op.o_operand[0]
    output_dtype = output_tile.data_type_str
    repeats = math.ceil(
        math.prod(output_tile.shape) * output_dtype.size /
        arc_config.vec_config.vec_size_single_repeat[output_dtype]
    )
    cycles = arc_config.lookup_vec_cycle(VecOpType.VECTOR_DUP, output_dtype, CycleType.COMPUTING_CYCLES) * repeats

    cycles += _tile_overhead_cycles(tile_op, VecOpType.VECTOR_DUP, output_dtype)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.CAST, op_type=TileOpType.PLAIN)
def plain_cast(tile_op: TileOpEntity) -> TileOpLatency:
    src_tensor = tile_op.i_operand[0]
    dst_tensor = tile_op.o_operand[0]
    if src_tensor.buffer_type != dst_tensor.buffer_type:
        raise Exception("cast input and output should in the same mem")

    if src_tensor.data_type_str == dst_tensor.data_type_str:
        logger.warning("cast instruction with same dtype, skip this instruction")
        return TileOpLatency(latency=0, unit_latency={}, cycles=0)

    # Ascend vconv 转换指令 (src_dtype -> dst_dtype). 对应 vec_cycle_*.csv / 微基准 vconv_*.
    # 无直接单指令的对用最接近的近似(注释标注), 不再静默降级成 CONV_F322F16.
    vec_inst = {
        (DType.FP32, DType.FP16):  VecOpType.CONV_F322F16,
        (DType.FP32, DType.BF16):  VecOpType.CONV_F322BF16,
        (DType.FP32, DType.INT32): VecOpType.CONV_F322S32R,
        (DType.FP32, DType.INT8):  VecOpType.CONV_F322S32R,   # 近似: 无 f322s8, 实为 fp32->fp16->int8 两步
        (DType.FP16, DType.FP32):  VecOpType.CONV_F162F32,
        (DType.FP16, DType.INT8):  VecOpType.CONV_F162S8R,
        (DType.BF16, DType.FP32):  VecOpType.CONV_BF162F32,
        (DType.INT32, DType.FP32): VecOpType.CONV_S322F32,
        (DType.INT32, DType.FP16): VecOpType.CONV_DEQ,        # int32->fp16 dequant (fused)
        (DType.INT8, DType.FP32):  VecOpType.CONV_S322F32,    # 近似: 无 s82f32
    }.get((src_tensor.data_type_str, dst_tensor.data_type_str))

    if vec_inst is None:
        # 未覆盖的转换对: 用 CONV_F322F16 作近似 fallback (与 master 行为一致, 保 ST 精度),
        # 不再返回 0 (会低估累计精度). 上面 dict 已覆盖常见 FP16/BF16/FP32/INT8/INT32 对.
        logger.warning(f"not support cast from {src_tensor.data_type_str} to {dst_tensor.data_type_str}, "
                       f"fallback to CONV_F322F16")
        vec_inst = VecOpType.CONV_F322F16

    arc_config = tile_op.context.arc_config
    repeats = math.ceil(
        math.prod(src_tensor.shape) * src_tensor.data_type_str.size / arc_config.vec_config.vec_size_single_repeat.get(
            src_tensor.data_type_str))
    cycles = arc_config.lookup_vec_cycle(vec_inst, src_tensor.data_type_str, CycleType.COMPUTING_CYCLES)

    cycles *= repeats

    cycles += _tile_overhead_cycles(tile_op, vec_inst, src_tensor.data_type_str)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=[TileOpCode.VIEW, TileOpCode.BARRIER, TileOpCode.NULL_OP, TileOpCode.ALLOC,
                         TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG, TileOpCode.TENSOR_MOVE, TileOpCode.AS_STRIDED,
                         TileOpCode.PACK],
                 op_type=[TileOpType.PLAIN, TileOpType.PyPTO])
def plain_empty(tile_op: TileOpEntity) -> TileOpLatency:
    return TileOpLatency(latency=0, unit_latency={}, cycles=0)


@tile_op_handler(opcode=TileOpCode.SCALAR_AIC, op_type=[TileOpType.PLAIN])
def plain_scalar_aic(tile_op: TileOpEntity) -> TileOpLatency:
    """
    Scalar 操作的时延计算

    arith. 开头的操作是 Scalar 操作，在 AIC_S 或 AIV_S 上执行
    返回1cycle的耗时
    """
    arc_config = tile_op.context.arc_config
    SCALAR_OP_LATENCY = 1 / arc_config.clock_freq  # 1cycle的耗时
    unit_latency = {CoreUnit.AIC_SCALAR: SCALAR_OP_LATENCY}

    return TileOpLatency(latency=SCALAR_OP_LATENCY, unit_latency=unit_latency, cycles=1)


@tile_op_handler(opcode=TileOpCode.ROUND, op_type=TileOpType.PLAIN)
def plain_round(tile_op: TileOpEntity) -> TileOpLatency:
    """
    Round (round half to even).

    - float: Cast<float,float,RINT> — vconv RINT 模式，等效一条 VEC 计算指令
    - half:  Cast<half→float> + Cast<RINT> + Cast<float→half> — 3 条指令

    注: Cast<float,float,RINT> 在 CCE 中是 vconv 指令的 RINT 模式，
    TileSim 中无独立类型，用 VADD(computing=2) 作为等价计算开销代理。
    """
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    output_tile = tile_op.o_operand[0]
    input_d_type = input_tile.data_type_str
    output_d_type = output_tile.data_type_str
    total_elements = math.prod(input_tile.shape)

    # Cast<float,float,RINT> 的计算开销等价于 VADD FP32 (computing=2)
    rint_proxy = VecOpType.VADD

    cycles = 0
    if input_d_type == DType.FP32:
        repeats = math.ceil(total_elements * input_d_type.size
                            / arc_config.vec_config.vec_size_single_repeat[input_d_type])
        cycles = arc_config.lookup_vec_cycle(rint_proxy, input_d_type, CycleType.COMPUTING_CYCLES) * repeats
    elif input_d_type == DType.FP16:
        vec_size = arc_config.vec_config.vec_size_single_repeat[input_d_type]
        elements_per_batch = vec_size / 2
        loop_count = math.ceil(total_elements / elements_per_batch)
        c1 = arc_config.lookup_vec_cycle(VecOpType.CONV_F162F32, input_d_type, CycleType.COMPUTING_CYCLES)
        c2 = arc_config.lookup_vec_cycle(rint_proxy, DType.FP32, CycleType.COMPUTING_CYCLES)
        c3 = arc_config.lookup_vec_cycle(VecOpType.CONV_F322F16, DType.FP32, CycleType.COMPUTING_CYCLES)
        cycles = loop_count * (c1 + c2 + c3)
    else:
        logger.warning(f"round not supported for dtype {input_d_type}")
        return TileOpLatency(latency=0, unit_latency={}, cycles=0)

    cycles += _tile_overhead_cycles(tile_op, rint_proxy, input_d_type)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.CUMSUM, op_type=TileOpType.PLAIN)
def plain_cumsum(tile_op: TileOpEntity) -> TileOpLatency:
    """
    CumSum along last axis using Sklansky parallel prefix sum.

    Source-verified on CANN 9.0.0 (CumsumOnewaySklansky):
      - No VCUMSUM instruction is used; only VADD + DataCopy(UB↔Reg)
      - Each Sklansky iteration: 2×DataCopy(UB→Reg) + VADD + DataCopy(Reg→UB)
      - All internal computation in FP32 (half→float Cast before, float→half after)
      - Number of iterations = ceil(log2(inner_dim))
    """
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    input_d_type = input_tile.data_type_str
    shape = input_tile.shape
    total_elements = math.prod(shape)

    vec_size = arc_config.vec_config.vec_size_single_repeat[input_d_type]
    compute_dtype = DType.FP32
    vec_size_fp32 = arc_config.vec_config.vec_size_single_repeat[compute_dtype]

    cycles = 0

    # FP16 → FP32 Cast before compute
    if input_d_type == DType.FP16:
        cast_in_repeats = math.ceil(total_elements * input_d_type.size / vec_size)
        cycles += cast_in_repeats * arc_config.lookup_vec_cycle(
            VecOpType.CONV_F162F32, input_d_type, CycleType.COMPUTING_CYCLES)

    # Determine inner dimension and row count
    if len(shape) >= 2:
        inner = shape[-1]
        rows = math.prod(shape[:-1])
    else:
        inner = shape[0]
        rows = 1

    if inner > 1:
        skylansky_iters = math.ceil(math.log2(inner))
        repeats_per_row = math.ceil(inner * compute_dtype.size / vec_size_fp32)

        # Each iteration: 2×DataCopy(UB→Reg) + VADD + DataCopy(Reg→UB) = 3×MOVEV + 1×VADD
        movev_cycle = arc_config.lookup_vec_cycle(
            VecOpType.MOVEV, compute_dtype, CycleType.COMPUTING_CYCLES)
        vadd_cycle = arc_config.lookup_vec_cycle(
            VecOpType.VADD, compute_dtype, CycleType.COMPUTING_CYCLES)
        per_iter_cost = 3 * movev_cycle + vadd_cycle

        cycles += rows * skylansky_iters * repeats_per_row * per_iter_cost

    # FP32 → FP16 Cast after compute
    if input_d_type == DType.FP16:
        cast_out_repeats = math.ceil(total_elements * compute_dtype.size / vec_size_fp32)
        cycles += cast_out_repeats * arc_config.lookup_vec_cycle(
            VecOpType.CONV_F322F16, compute_dtype, CycleType.COMPUTING_CYCLES)

    cycles += _tile_overhead_cycles(tile_op, VecOpType.VADD, compute_dtype)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.SCALAR_AIV, op_type=[TileOpType.PLAIN])
def plain_scalar_aiv(tile_op: TileOpEntity) -> TileOpLatency:
    """
    Scalar 操作的时延计算

    arith. 开头的操作是 Scalar 操作，在 AIC_S 或 AIV_S 上执行
    返回1cycle的耗时
    """
    arc_config = tile_op.context.arc_config
    SCALAR_OP_LATENCY = 1 / arc_config.clock_freq  # 1cycle的耗时
    unit_latency = {CoreUnit.AIV_SCALAR: SCALAR_OP_LATENCY}

    return TileOpLatency(latency=SCALAR_OP_LATENCY, unit_latency=unit_latency, cycles=1)


@tile_op_handler(opcode=TileOpCode.POW, op_type=TileOpType.PLAIN)
def plain_pow(tile_op: TileOpEntity) -> TileOpLatency:
    """
    Pow (base^exp) using VLN + VMUL + VEXP on A2/A3 platform.

    Implements: exp(ln(|base|) * exp)

    A2/A3 source-verified (TPow.hpp):
      Pass 1 (NeedAbs=true):  VABS → pipe_barrier → VLN → pipe_barrier → VMUL → pipe_barrier → VEXP
      Pass 2 (NeedAbs=false): VLN → pipe_barrier → VMUL → pipe_barrier → VEXP

    Each pass runs repeats times. Two separate binary passes.
    Scalar-side special case handling (vcmps/vsel/vneg) is negligible overhead.
    """
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]  # base
    input_d_type = input_tile.data_type_str
    total_elements = math.prod(input_tile.shape)

    repeats = math.ceil(
        total_elements * input_d_type.size
        / arc_config.vec_config.vec_size_single_repeat[input_d_type])

    # Per-repeat computing cycles (A2/A3):
    #   Pass 1: VABS(1) + VLN(2) + VMUL(2) + VEXP = 1+2+2+2(FP32) or 1+2+2+4(FP16)
    #   Pass 2:         VLN(2) + VMUL(2) + VEXP = 2+2+2(FP32) or 2+2+4(FP16)
    vabs_c = arc_config.lookup_vec_cycle(VecOpType.VABS, input_d_type, CycleType.COMPUTING_CYCLES)
    vln_c = arc_config.lookup_vec_cycle(VecOpType.LOG, input_d_type, CycleType.COMPUTING_CYCLES)  # VLN=LOG
    vmul_c = arc_config.lookup_vec_cycle(VecOpType.VMUL, input_d_type, CycleType.COMPUTING_CYCLES)
    vexp_c = arc_config.lookup_vec_cycle(VecOpType.VEXP, input_d_type, CycleType.COMPUTING_CYCLES)

    cycles = repeats * (vabs_c + vln_c + vmul_c + vexp_c)  # Pass 1
    cycles += repeats * (vln_c + vmul_c + vexp_c)          # Pass 2

    cycles += _tile_overhead_cycles(tile_op, VecOpType.VEXP, input_d_type)

    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)
