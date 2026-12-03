# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

from core.arch.performance import VectorRequest
from core.common.entity import VecOpType, CycleType, DType, CoreUnit
from core.common.log_format import logging
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler, TileOpType, TileOpCode
from core.backend.tile_op_costmodel.plain_ops.vec_overhead import (
    completion_wait_cycles,
    estimate_tiles_per_core,
    tile_overhead_cycles,
)

logger = logging.getLogger(__name__)


def _vec_cycles(arc_config, intrinsic, dtype, cycle_type, repeat=1):
    return arc_config.performance.predict_vector(
        VectorRequest(intrinsic, dtype, cycle_type, repeat=repeat)
    ).cycles

tile_op_to_inst = {
    TileOpCode.ADD: VecOpType.VADD,
    TileOpCode.SUB: VecOpType.VSUB,
    TileOpCode.MUL: VecOpType.VMUL,
    # A2/A3 lowers bitwise-and to VAND.  The vector performance profile has no
    # calibrated VAND entry yet, so preserve the TileOp semantics while using
    # VMUL only as an explicit same-pipeline latency proxy.
    TileOpCode.BITWISE_AND: VecOpType.VMUL,
    # A2/A3 lowers bitwise-not to VNOT.  Preserve the TileOp semantics while
    # using VABS only as an explicit latency proxy until VNOT is calibrated.
    TileOpCode.BITWISE_NOT: VecOpType.VABS,
    # A2/A3 lowers bitwise-or to VOR.  Preserve the TileOp semantics while
    # using VADD only as an explicit latency proxy until VOR is calibrated.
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
    TileOpCode.BROADCAST: VecOpType.VBRCB,
    TileOpCode.SELECT: VecOpType.VSEL,
    TileOpCode.NOT_EQUAL: VecOpType.VCMPV_NE,
    TileOpCode.GREATER_EQUAL: VecOpType.VCMPV_GE,
    TileOpCode.EQUAL: VecOpType.CMPV_EQ,
    TileOpCode.GREATER: VecOpType.VCMPV_GE,  # strict-greater 无 VCMPV_GT 数据，用 compare 趟代理（值语义差异不影响成本）
    TileOpCode.LESS_EQUAL: VecOpType.VCMPV_GE,  # le(x,y) ≡ ge(y,x)：操作数交换后严格等价，非近似
    TileOpCode.LESS: VecOpType.VCMPV_GE,  # lt(x,y) ≡ gt(y,x)；无 VCMPV_LT 数据，compare 趟代理（严格性同 GREATER 口径）
    TileOpCode.LOG: VecOpType.LOG,
    TileOpCode.TRANSPOSE: VecOpType.VTRANS
}


@tile_op_handler(opcode=[TileOpCode.ADD, TileOpCode.SUB, TileOpCode.MUL, TileOpCode.BITWISE_AND, TileOpCode.BITWISE_OR, TileOpCode.DIV, TileOpCode.MAX, TileOpCode.MIN,
                         TileOpCode.BITWISE_NOT, TileOpCode.EXP, TileOpCode.RELU, TileOpCode.LOG,
                         TileOpCode.MULS, TileOpCode.ADDS, TileOpCode.SUBS, TileOpCode.DIVS, TileOpCode.MAXS,
                         TileOpCode.MINS, TileOpCode.BROADCAST, TileOpCode.SELECT, TileOpCode.NOT_EQUAL,
                         TileOpCode.EQUAL, TileOpCode.GREATER_EQUAL, TileOpCode.GREATER, TileOpCode.LESS_EQUAL,
                         TileOpCode.LESS, TileOpCode.TRANSPOSE
                         ],
                 op_type=TileOpType.PLAIN)
def plain_simple_op_based_on_cce(tile_op: TileOpEntity) -> TileOpLatency:
    arc_config = tile_op.context.arc_config
    # 基础指令，可以直接关联cce名称
    vec_inst = tile_op_to_inst.get(tile_op.opcode)
    if vec_inst is None:
        raise KeyError(f"tile_op {tile_op.opcode} is not supported in plain_simple_op_based_on_cce now")

    # A ternary select starts with a boolean predicate, not computation data.
    # Preserve the legacy two-input estimate; bill ternary work by its result.
    ternary_select = tile_op.opcode == TileOpCode.SELECT and len(tile_op.i_operand) == 3
    input_tile = tile_op.o_operand[0] if ternary_select else tile_op.i_operand[0]
    input_d_type = input_tile.data_type_str
    profile_dtype = (
        DType.FP32
        if tile_op.opcode == TileOpCode.DIVS
        and input_d_type in {DType.INT8, DType.INT16, DType.INT32, DType.INT64, DType.UINT8, DType.UINT64}
        else input_d_type
    )
    # A broadcast writes every output element even when its source is smaller.
    workload_shape = (
        tile_op.o_operand[0].shape
        if tile_op.opcode in {TileOpCode.ADD, TileOpCode.MUL, TileOpCode.BITWISE_AND,
                              TileOpCode.BITWISE_OR, TileOpCode.DIV, TileOpCode.BROADCAST} and tile_op.o_operand
        else input_tile.shape
    )
    if math.prod(workload_shape) == 0:
        return TileOpLatency(latency=0, unit_latency={}, cycles=0)
    repeats = math.ceil(
        math.prod(workload_shape) * profile_dtype.size
        / arc_config.vec_config.vec_size_single_repeat[profile_dtype])
    cycles = _vec_cycles(arc_config, vec_inst, profile_dtype, CycleType.COMPUTING_CYCLES, repeat=repeats)

    cycles += tile_overhead_cycles(tile_op, vec_inst, profile_dtype)

    latency = cycles / arc_config.aiv_clock_freq
    metadata = {}
    if profile_dtype != input_d_type:
        metadata = {
            "profile_proxy": f"{vec_inst.value} FP32 for uncalibrated {input_d_type.desc}",
            "semantic_instruction": "integer scalar division",
        }
    return TileOpLatency(
        latency=latency,
        unit_latency={CoreUnit.VEC: latency},
        cycles=cycles,
        metadata=metadata,
    )


@tile_op_handler(opcode=TileOpCode.VEC_DUP, op_type=TileOpType.PLAIN)
def plain_vec_dup(tile_op: TileOpEntity) -> TileOpLatency:
    """Model AscendC ``Duplicate`` as the A2/A3 ``VECTOR_DUP`` instruction."""
    arc_config = tile_op.context.arc_config
    output_tile = tile_op.o_operand[0]
    dtype = output_tile.data_type_str
    if math.prod(output_tile.shape) == 0:
        return TileOpLatency(latency=0, unit_latency={}, cycles=0)
    repeats = math.ceil(
        math.prod(output_tile.shape) * dtype.size
        / arc_config.vec_config.vec_size_single_repeat[dtype]
    )
    cycles = _vec_cycles(
        arc_config, VecOpType.VECTOR_DUP, dtype, CycleType.COMPUTING_CYCLES, repeat=repeats
    )
    cycles += tile_overhead_cycles(tile_op, VecOpType.VECTOR_DUP, dtype)
    latency = cycles / arc_config.aiv_clock_freq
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
        reduce_op = VecOpType.VCGMIN
    else:
        raise Exception(f"not support opcode {tile_op.opcode.name}")

    # 一次repeat执行多少元素
    elements_single_repeat = arc_config.vec_config.vec_size_single_repeat[input_d_type] / input_d_type.size

    # independent_reductions（移植自 master）：按 reduce_axis 把张量拆成多条独立归约，
    # 每条长度为 reduce_axis 维大小，计算与同步开销都按独立归约条数放大。
    independent_reductions = 1
    reduce_length = math.prod(input_tile.shape)
    attrs = tile_op.attrs or {}
    if attrs.get("independent_reductions", False):
        # DSL 链路 attrs 键为 axis，expansions 链路为 reduce_axis，两者兼容
        reduce_axis = attrs.get("reduce_axis", attrs.get("axis"))
        if not isinstance(reduce_axis, int):
            raise ValueError("independent reductions require an integer reduce_axis")
        reduce_axis %= len(input_tile.shape)
        reduce_length = input_tile.shape[reduce_axis]
        independent_reductions = math.prod(input_tile.shape) // reduce_length

    repeats = math.ceil(reduce_length / elements_single_repeat)

    cycles = 0
    compute_cycle_reduce = _vec_cycles(arc_config, reduce_op, input_d_type, CycleType.COMPUTING_CYCLES)
    # 不需要基础操作
    if repeats == 1:
        cycles += compute_cycle_reduce * independent_reductions
        if tile_op.context.barrier:
            cycles += (
                completion_wait_cycles(arc_config, reduce_op, input_d_type)
                * estimate_tiles_per_core(tile_op)
                * max(1, tile_op.context.core_num)
            )
    else:
        basic_repeat = 0
        loop = 0
        if tile_op.context.barrier:
            loop = estimate_tiles_per_core(tile_op) * max(1, tile_op.context.core_num)
        reduce_levels = 0
        while repeats > 1:
            reduce_levels += 1
            basic_repeat += repeats - 1
            repeats = math.ceil(repeats / elements_single_repeat)
        loop += reduce_levels * independent_reductions
        basic_completion_wait = completion_wait_cycles(arc_config, basic_op, input_d_type)
        reduce_completion_wait = completion_wait_cycles(arc_config, reduce_op, input_d_type)

        # 基础操作的计算时间: startup once + basic_repeat × per_beat.
        # Must NOT multiply repeat=1 result externally — that would count startup
        # basic_repeat times instead of once (16× inflation for reduce_max/reduce_sum).
        cycles += _vec_cycles(
            arc_config, basic_op, input_d_type, CycleType.COMPUTING_CYCLES, repeat=basic_repeat
        ) * independent_reductions
        # 每轮内部可以进行并行，但是两轮之间需要同步
        cycles += loop * basic_completion_wait
        # 最后一轮的reduce操作
        cycles += (compute_cycle_reduce + reduce_completion_wait) * independent_reductions
    if tile_op.context.include_head:
        cycles += (
            _vec_cycles(arc_config, reduce_op, input_d_type, CycleType.HEAD_CYCLES)
            * max(1, tile_op.context.core_num)
        )
    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.BITSORT, op_type=TileOpType.PLAIN)
def plain_bitsort(tile_op: TileOpEntity) -> TileOpLatency:
    """Model bitsort as 32-element bitonic sorts followed by merge stages.

    移植自 master（VBS32 双调排序 + VMS4V2 merge），API 适配 dev_zzh。
    """
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    input_dtype = input_tile.data_type_str
    sort_size = input_tile.shape[-1] if input_tile.shape else 1
    row_count = math.prod(input_tile.shape[:-1]) if len(input_tile.shape) > 1 else 1

    blocks_per_row = math.ceil(sort_size / 32)
    merge_stages = math.ceil(math.log(blocks_per_row, 4)) if blocks_per_row > 1 else 0
    bit_sort_cycles = _vec_cycles(arc_config, VecOpType.VBS32, input_dtype, CycleType.COMPUTING_CYCLES)
    merge_cycles = _vec_cycles(arc_config, VecOpType.VMS4V2, input_dtype, CycleType.COMPUTING_CYCLES)
    cycles = row_count * blocks_per_row * (bit_sort_cycles + merge_stages * merge_cycles)

    cycles += tile_overhead_cycles(tile_op, VecOpType.VMS4V2, input_dtype)

    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.TOPK, op_type=TileOpType.PLAIN)
def plain_topk(tile_op: TileOpEntity) -> TileOpLatency:
    """TopK 部分选择代价模型（NPU 实现 TopKV2 radix sort）。

    CANN aclnnTopk 是分发器（ops-math/math/topk/op_api/topk.cpp）：
      - 910B/910_93 上 FP16/FP32/BF16 → AICore TopKV2；950 上几乎所有 dtype → AICore
        TopKV2（arch35 kernel：radix_sort_topk_b8/b16/b32/b64.h，每 8bit 一趟
        Histogram(计数)+前缀和+scatter，趟数 = dtype 字节数；另有 k 胜者 merge/sort 阶段）。
      - AICPU TopK（topk_aicpu.cpp：k 大小堆）为兜底路径，按决策不建模。
    tilesim 无 Histogram/Scatter 指令模型：radix 每趟以 VCGADD（count-accumulate）
    按数据量近似，scatter 搬运未建模（VPLACEHOLDER，需 micro-benchmark）；
    整体为保守近似。

    k/dim/largest/sorted 由 DIRECT_MAP + DIRECT_OP_ATTRS 显式携带在 TileOp attrs；attrs 缺失时
    （median/kthvalue 等序统计 DIRECT_MAP 路径）回退输出 shape 推断。
    """
    arc_config = tile_op.context.arc_config
    attrs = tile_op.attrs or {}
    input_tile = tile_op.i_operand[0]
    output_tile = tile_op.o_operand[0] if tile_op.o_operand else None
    in_shape = list(input_tile.shape or [])
    out_shape = list(output_tile.shape) if output_tile is not None else None
    input_d_type = input_tile.data_type_str

    # 归约轴与 k：优先显式 attrs（topk expansion 携带）；缺失时回退 shape 推断
    ndim = len(in_shape)
    dim = attrs.get("dim", -1)
    if dim is None:
        dim = -1
    if ndim:
        dim = int(dim) % ndim
    inner = in_shape[dim] if in_shape else 1

    k = attrs.get("k")
    if k is None:
        if out_shape and len(out_shape) == len(in_shape):
            k = out_shape[dim]
        else:
            k = inner
    if inner <= 0:
        inner = 1
    k = max(1, min(int(k), inner))
    rows = math.prod(in_shape[:dim] + in_shape[dim + 1:]) if len(in_shape) > 1 else 1

    vec_size = arc_config.vec_config.vec_size_single_repeat[input_d_type]
    cmp_cycle = _vec_cycles(arc_config, VecOpType.VCMPV_GE, DType.FP32, CycleType.COMPUTING_CYCLES)
    sel_cycle = _vec_cycles(arc_config, VecOpType.VSEL, DType.FP32, CycleType.COMPUTING_CYCLES)
    vcgadd_cycle = _vec_cycles(arc_config, VecOpType.VCGADD, DType.FP32, CycleType.COMPUTING_CYCLES)

    cycles = 0
    if inner > 1:
        # AICore TopKV2 radix sort：趟数 = dtype 字节数（每 8bit 一趟）
        passes = max(1, int(input_d_type.size))
        repeats_per_row = math.ceil(inner * input_d_type.size / vec_size)
        # 每趟 Histogram(计数) 以 VCGADD 近似；桶前缀和与 scatter 搬运未建模
        cycles += rows * passes * repeats_per_row * vcgadd_cycle
        if attrs.get("sorted", True) and k > 1:
            # k 胜者有序化：O(k log k) compare-swap
            k_repeats = max(1, math.ceil(k * input_d_type.size / vec_size))
            cycles += rows * max(1, math.ceil(math.log2(k))) * k_repeats * (cmp_cycle + sel_cycle)

    cycles += tile_overhead_cycles(tile_op, VecOpType.VSEL, DType.FP32)

    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.CAST, op_type=TileOpType.PLAIN)
def plain_cast(tile_op: TileOpEntity) -> TileOpLatency:
    src_tensor = tile_op.i_operand[0]
    dst_tensor = tile_op.o_operand[0]
    # CAST 成本只与转换数据量有关。输入/输出所在内存的搬运由 roofline eval
    # 的 copy-in/copy-out 负责（如 L0C->L2->UB）；静态 mem 标签只描述数据
    # 所在层级（cube 输出在 L0C、普通张量在 GM），不代表 vec 处理位置（UB），
    # 因此不再要求输入输出同 mem（否则 conv 展开 GEMM 后接直接 to 会误杀）。

    if src_tensor.data_type_str == dst_tensor.data_type_str:
        return TileOpLatency(latency=0, unit_latency={}, cycles=0)

    instructions = []
    if src_tensor.data_type_str == DType.FP32:
        if dst_tensor.data_type_str == DType.FP16:
            instructions = [(VecOpType.CONV_F322F16, DType.FP32)]
        elif dst_tensor.data_type_str == DType.BF16:
            instructions = [(VecOpType.CONV_F322BF16, DType.FP32)]
        elif dst_tensor.data_type_str == DType.INT32:
            instructions = [(VecOpType.CONV_F322S32R, DType.FP32)]
        elif dst_tensor.data_type_str == DType.INT8:
            instructions = [
                (VecOpType.CONV_F322F16, DType.FP32),
                (VecOpType.CONV_F162S8R, DType.FP16),
            ]
    elif src_tensor.data_type_str == DType.FP16:
        if dst_tensor.data_type_str == DType.FP32:
            instructions = [(VecOpType.CONV_F162F32, DType.FP16)]
        elif dst_tensor.data_type_str == DType.BF16:
            instructions = [
                (VecOpType.CONV_F162F32, DType.FP16),
                (VecOpType.CONV_F322BF16, DType.FP32),
            ]
        elif dst_tensor.data_type_str == DType.INT32:
            instructions = [
                (VecOpType.CONV_F162F32, DType.FP16),
                (VecOpType.CONV_F322S32R, DType.FP32),
            ]
        elif dst_tensor.data_type_str == DType.INT8:
            instructions = [(VecOpType.CONV_F162S8R, DType.FP16)]
    elif src_tensor.data_type_str == DType.BF16:
        if dst_tensor.data_type_str == DType.FP32:
            instructions = [(VecOpType.CONV_BF162F32, DType.BF16)]
        elif dst_tensor.data_type_str == DType.FP16:
            instructions = [
                (VecOpType.CONV_BF162F32, DType.BF16),
                (VecOpType.CONV_F322F16, DType.FP32),
            ]
        elif dst_tensor.data_type_str == DType.INT32:
            instructions = [
                (VecOpType.CONV_BF162F32, DType.BF16),
                (VecOpType.CONV_F322S32R, DType.FP32),
            ]
    elif src_tensor.data_type_str == DType.INT32:
        if dst_tensor.data_type_str == DType.FP32:
            instructions = [(VecOpType.CONV_S322F32, DType.INT32)]
        elif dst_tensor.data_type_str == DType.FP16:
            instructions = [
                (VecOpType.CONV_S322F32, DType.INT32),
                (VecOpType.CONV_F322F16, DType.FP32),
            ]
        elif dst_tensor.data_type_str == DType.BF16:
            instructions = [
                (VecOpType.CONV_S322F32, DType.INT32),
                (VecOpType.CONV_F322BF16, DType.FP32),
            ]
    elif src_tensor.data_type_str == DType.INT8:
        dequant = (VecOpType.CONV_DEQ, DType.FP16, DType.INT8)
        if dst_tensor.data_type_str == DType.FP16:
            instructions = [dequant]
        elif dst_tensor.data_type_str == DType.FP32:
            instructions = [dequant, (VecOpType.CONV_F162F32, DType.FP16)]
    elif src_tensor.data_type_str == DType.INT64:
        if dst_tensor.data_type_str in {DType.FP16, DType.FP32, DType.BF16, DType.INT32}:
            # CANN 910B uses direct cast/round for these routes. TileSim has no
            # calibrated S64 conversion row, so use the calibrated FP32
            # CONV_F322F16 row as an explicit proxy while retaining INT64 width.
            instructions = [(VecOpType.CONV_F322F16, DType.FP32, DType.INT64)]

    if not instructions:
        logger.warning(
            f"cast from {src_tensor.data_type_str} to {dst_tensor.data_type_str} has no dedicated "
            "plain costmodel; fallback to CONV_F322F16"
        )
        instructions = [(VecOpType.CONV_F322F16, DType.FP32)]

    arc_config = tile_op.context.arc_config
    total_elements = math.prod(src_tensor.shape)
    cycles = 0
    for instruction in instructions:
        vec_inst, instruction_dtype = instruction[:2]
        workload_dtype = instruction[2] if len(instruction) > 2 else instruction_dtype
        repeats = math.ceil(
            total_elements * workload_dtype.size
            / arc_config.vec_config.vec_size_single_repeat[workload_dtype]
        )
        cycles += _vec_cycles(
            arc_config, vec_inst, instruction_dtype, CycleType.COMPUTING_CYCLES, repeat=repeats
        )

    vec_inst, instruction_dtype = instructions[-1][:2]
    cycles += tile_overhead_cycles(tile_op, vec_inst, instruction_dtype)

    latency = cycles / arc_config.aiv_clock_freq
    metadata = {}
    if src_tensor.data_type_str == DType.INT64:
        metadata["profile_proxy"] = (
            f"FP32 CONV_F322F16 profile for uncalibrated INT64->{dst_tensor.data_type_str.desc} CANN cast"
        )
    return TileOpLatency(
        latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles, metadata=metadata,
    )


@tile_op_handler(opcode=[TileOpCode.VIEW, TileOpCode.ASSEMBLE, TileOpCode.BARRIER, TileOpCode.NULL_OP, TileOpCode.ALLOC,
                         TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG],
                 op_type=TileOpType.PLAIN)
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
        cycles = _vec_cycles(
            arc_config, rint_proxy, input_d_type, CycleType.COMPUTING_CYCLES, repeat=repeats
        )
    elif input_d_type == DType.FP16:
        vec_size = arc_config.vec_config.vec_size_single_repeat[input_d_type]
        elements_per_batch = vec_size / 2
        loop_count = math.ceil(total_elements / elements_per_batch)
        c1 = _vec_cycles(
            arc_config, VecOpType.CONV_F162F32, input_d_type, CycleType.COMPUTING_CYCLES, repeat=loop_count
        )
        c2 = _vec_cycles(
            arc_config, rint_proxy, DType.FP32, CycleType.COMPUTING_CYCLES, repeat=loop_count
        )
        c3 = _vec_cycles(
            arc_config, VecOpType.CONV_F322F16, DType.FP32, CycleType.COMPUTING_CYCLES, repeat=loop_count
        )
        cycles = c1 + c2 + c3
    else:
        raise NotImplementedError(f"round for dtype {input_d_type} has no engineering costmodel")

    cycles += tile_overhead_cycles(tile_op, rint_proxy, input_d_type)

    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.FLOOR, op_type=TileOpType.PLAIN)
def plain_floor(tile_op: TileOpEntity) -> TileOpLatency:
    """Model A2/A3 Floor as the source-level CAST_FLOOR vector cast chain."""
    input_dtype = tile_op.i_operand[0].data_type_str
    if input_dtype in {DType.FP16, DType.FP32}:
        latency = plain_round(tile_op)
    else:
        arc_config = tile_op.context.arc_config
        elements = math.prod(tile_op.o_operand[0].shape)
        repeats = math.ceil(
            elements * DType.FP32.size
            / arc_config.vec_config.vec_size_single_repeat[DType.FP32]
        )
        cycles = _vec_cycles(
            arc_config, VecOpType.VADD, DType.FP32,
            CycleType.COMPUTING_CYCLES, repeat=repeats,
        )
        cycles += tile_overhead_cycles(tile_op, VecOpType.VADD, DType.FP32)
        value = cycles / arc_config.aiv_clock_freq
        latency = TileOpLatency(
            latency=value, unit_latency={CoreUnit.VEC: value}, cycles=cycles
        )
    latency.metadata.update({
        "semantic_instruction": "CAST_FLOOR",
        "profile_proxy": (
            "ROUND cast chain" if input_dtype in {DType.FP16, DType.FP32}
            else f"FP32 cast proxy for uncalibrated {input_dtype.desc} floor"
        ),
        "source_generation": "A2/A3 arch32 (npu_arch_2201)",
    })
    return latency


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
        cycles += _vec_cycles(arc_config,
            VecOpType.CONV_F162F32, input_d_type, CycleType.COMPUTING_CYCLES, repeat=cast_in_repeats)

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
        movev_cycle = _vec_cycles(arc_config,
            VecOpType.MOVEV, compute_dtype, CycleType.COMPUTING_CYCLES, repeat=repeats_per_row)
        vadd_cycle = _vec_cycles(arc_config,
            VecOpType.VADD, compute_dtype, CycleType.COMPUTING_CYCLES, repeat=repeats_per_row)
        per_iter_cost = 3 * movev_cycle + vadd_cycle

        cycles += rows * skylansky_iters * per_iter_cost

    # FP32 → FP16 Cast after compute
    if input_d_type == DType.FP16:
        cast_out_repeats = math.ceil(total_elements * compute_dtype.size / vec_size_fp32)
        cycles += _vec_cycles(arc_config,
            VecOpType.CONV_F322F16, compute_dtype, CycleType.COMPUTING_CYCLES, repeat=cast_out_repeats)

    cycles += tile_overhead_cycles(tile_op, VecOpType.VADD, compute_dtype)

    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.SCALAR_AIV, op_type=[TileOpType.PLAIN])
def plain_scalar_aiv(tile_op: TileOpEntity) -> TileOpLatency:
    """
    Scalar 操作的时延计算

    arith. 开头的操作是 Scalar 操作，在 AIC_S 或 AIV_S 上执行
    返回1cycle的耗时
    """
    arc_config = tile_op.context.arc_config
    SCALAR_OP_LATENCY = 1 / arc_config.aiv_clock_freq  # 1cycle的耗时
    unit_latency = {CoreUnit.AIV_SCALAR: SCALAR_OP_LATENCY}

    return TileOpLatency(latency=SCALAR_OP_LATENCY, unit_latency=unit_latency, cycles=1)
