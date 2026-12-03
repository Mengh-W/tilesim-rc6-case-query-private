# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
PLAIN costmodels for the additional theoretical-path TileOpCodes migrated from
gamma (index / gather / scatter-write / range / random / permute / expand / pad /
sort / pow).

These are coarse, documented approximations consistent with the rest of the
THEO theoretical path: elementwise/index ops are priced as vector instructions
over their output element count. Each carries an "approx" support level in
`op_mapper` so the frontend report explains the modeling assumption.
"""

import math

from core.arch.performance import VectorRequest
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.backend.tile_op_costmodel.plain_ops.vec_overhead import tile_overhead_cycles
from core.common.entity import VecOpType, CycleType, CoreUnit, DType
from core.common.tile_op_enum import TileOpCode, TileOpType


def _prod(shape) -> int:
    p = 1
    for s in shape:
        p *= int(s)
    return p


def _vec_proxy_cost(arc_config, total_elements, dtype, vec_inst) -> TileOpLatency:
    """Price an op as `vec_inst` over `total_elements` outputs; fall back to a
    rough cycle estimate if the intrinsic/dtype pair is unsupported."""
    vec = arc_config.vec_config
    try:
        vec_size = vec.vec_size_single_repeat[dtype]
    except (KeyError, TypeError):
        vec_size = max(1, getattr(dtype, "size", 4))
    repeats = math.ceil(total_elements * dtype.size / vec_size) if vec_size else total_elements
    try:
        cycles = arc_config.performance.predict_vector(
            VectorRequest(vec_inst, dtype, CycleType.COMPUTING_CYCLES, repeat=repeats)).cycles
    except Exception:
        cycles = repeats * 4  # rough fallback (1 move + 1 compute per repeat)
    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=int(cycles))


@tile_op_handler(opcode=TileOpCode.GATHER, op_type=TileOpType.PLAIN)
def plain_gather(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    d = out.data_type_str
    return _vec_proxy_cost(tile_op.context.arc_config, _prod(out.shape), d, VecOpType.VSEL)


@tile_op_handler(opcode=TileOpCode.INDEX_GATHER, op_type=TileOpType.PLAIN)
def plain_index_gather(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    d = out.data_type_str
    return _vec_proxy_cost(tile_op.context.arc_config, _prod(out.shape), d, VecOpType.VSEL)


@tile_op_handler(opcode=TileOpCode.INDEX_PUT, op_type=TileOpType.PLAIN)
def plain_index_put(tile_op: TileOpEntity) -> TileOpLatency:
    attrs = tile_op.attrs or {}
    if attrs.get("slice_mode") in ("slice_scatter", "select_scatter"):
        # 切片/单点写只覆盖 src（value）体量（slice_scatter → CANN SliceWrite
        # 按行 memcpy；select_scatter → 拷贝 + strided 写，均不写满输出）；
        # VADD 按写入体量计，避免按完整输出高估。
        if len(tile_op.i_operand) > 1:
            src = tile_op.i_operand[1]
            d = src.data_type_str
            return _vec_proxy_cost(tile_op.context.arc_config, _prod(src.shape), d, VecOpType.VADD)
    out = tile_op.o_operand[0]
    d = out.data_type_str
    return _vec_proxy_cost(tile_op.context.arc_config, _prod(out.shape), d, VecOpType.VADD)


@tile_op_handler(opcode=TileOpCode.PERMUTE, op_type=TileOpType.PLAIN)
def plain_permute(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    src = tile_op.i_operand[0] if tile_op.i_operand else out
    d = src.data_type_str
    return _vec_proxy_cost(tile_op.context.arc_config, _prod(out.shape), d, VecOpType.VTRANS)


@tile_op_handler(opcode=TileOpCode.EXPAND, op_type=TileOpType.PLAIN)
def plain_expand(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    src = tile_op.i_operand[0] if tile_op.i_operand else out
    d = src.data_type_str
    return _vec_proxy_cost(tile_op.context.arc_config, _prod(out.shape), d, VecOpType.VBRCB)


@tile_op_handler(opcode=TileOpCode.PAD, op_type=TileOpType.PLAIN)
def plain_pad(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    src = tile_op.i_operand[0] if tile_op.i_operand else out
    d = src.data_type_str
    return _vec_proxy_cost(tile_op.context.arc_config, _prod(out.shape), d, VecOpType.VADD)


@tile_op_handler(opcode=TileOpCode.POW, op_type=TileOpType.PLAIN)
def plain_pow(tile_op: TileOpEntity) -> TileOpLatency:
    out = tile_op.o_operand[0]
    d = out.data_type_str
    arc_config = tile_op.context.arc_config
    vec = arc_config.vec_config
    try:
        vec_size = vec.vec_size_single_repeat[d]
    except (KeyError, TypeError):
        vec_size = max(1, getattr(d, "size", 4))
    repeats = math.ceil(_prod(out.shape) * d.size / vec_size) if vec_size else _prod(out.shape)
    cycles = arc_config.performance.predict_vector(
        VectorRequest(VecOpType.VEXP, d, CycleType.COMPUTING_CYCLES, repeat=repeats)
    ).cycles
    cycles += tile_overhead_cycles(tile_op, VecOpType.VEXP, d)
    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


@tile_op_handler(opcode=TileOpCode.SORT_INDICES, op_type=TileOpType.PLAIN)
def plain_sort_indices(tile_op: TileOpEntity) -> TileOpLatency:
    """Full sort with indices（AICore SortWithIndex radix sort 建模）。

    CANN aclnnSort → AICore SortWithIndex（ops-math/math/sort_with_index，
    arch35/A5，MIX_AIV_1_0）：radix sort，每 8bit 一趟 Histogram(计数)+前缀和+
    scatter（radix_sort_with_index_*.h，趟数 = dtype 字节数），并携带索引移动。
    tilesim 无 Histogram/Scatter 指令模型：每趟以 VCGADD（计数）+ VSEL（索引
    选择）按数据量近似，scatter 搬运未建模（VPLACEHOLDER）。

    dim 由 DIRECT_OP_ATTRS 显式携带（argsort）；缺失时回退最后一轴（sort 等
    DIRECT_MAP 路径）。descending/stable 为语义分支，成本中性。
    """
    arc_config = tile_op.context.arc_config
    attrs = tile_op.attrs or {}
    input_tile = tile_op.i_operand[0] if tile_op.i_operand else tile_op.o_operand[0]
    in_shape = list(input_tile.shape or [])
    input_d_type = input_tile.data_type_str

    ndim = len(in_shape)
    dim = attrs.get("dim", -1)
    if dim is None:
        dim = -1
    if ndim:
        dim = int(dim) % ndim
    inner = in_shape[dim] if in_shape else 1
    rows = _prod(in_shape[:dim] + in_shape[dim + 1:]) if ndim > 1 else 1

    vec_size = arc_config.vec_config.vec_size_single_repeat[input_d_type]
    passes = max(1, int(input_d_type.size))
    repeats_per_row = math.ceil(inner * input_d_type.size / vec_size)
    vcgadd_cycle = arc_config.performance.predict_vector(
        VectorRequest(VecOpType.VCGADD, DType.FP32, CycleType.COMPUTING_CYCLES)).cycles
    sel_cycle = arc_config.performance.predict_vector(
        VectorRequest(VecOpType.VSEL, DType.FP32, CycleType.COMPUTING_CYCLES)).cycles

    cycles = 0
    if inner > 1:
        # 每趟：Histogram(VCGADD) + 索引选择(VSEL)；scatter 搬运未建模
        cycles += rows * passes * repeats_per_row * (vcgadd_cycle + sel_cycle)

    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=int(cycles))


@tile_op_handler(opcode=TileOpCode.FFT, op_type=TileOpType.PLAIN)
def plain_fft(tile_op: TileOpEntity) -> TileOpLatency:
    """FFT/IFFT：O(N·Σ log2(L_i)) 蝶形运算，按实运算量计 VADD 代理。

    真实 kernel 为 Cooley-Tukey / Bluestein（ops-math/math/rfft1_d，arch35/A5）；
    每个蝶形 ≈ 复数乘(4 实乘+2 实加) + 复数加(2 实加) ≈ 8 实运算。
    s（逆变换输出长度）与 dim 显式携带，决定各轴变换长度与蝶形趟数。
    """
    arc_config = tile_op.context.arc_config
    attrs = tile_op.attrs or {}
    out = tile_op.o_operand[0]
    src = tile_op.i_operand[0] if tile_op.i_operand else out
    d = out.data_type_str
    in_shape = list(src.shape or [])
    out_shape = list(out.shape or [])
    # 逆变换（c2r）以输出实数全频体量为基准；正变换（r2c）以输入实数全频体量为基准
    # （rfft 输出为半谱，按输出体量会低估蝶形趟数约 2 倍）。
    if attrs.get("inverse"):
        n_total = _prod(out_shape) if out_shape else _prod(in_shape)
    else:
        n_total = _prod(in_shape) if in_shape else _prod(out_shape)
    dims = attrs.get("dim") or []
    s = attrs.get("s") or []
    ndim = len(in_shape) or len(out_shape)
    if not dims:
        dims = [ndim - 1]
    lengths = []
    for i, dm in enumerate(dims):
        if i < len(s) and s[i] is not None:
            lengths.append(int(s[i]))
        elif ndim and 0 <= int(dm) < len(in_shape):
            lengths.append(int(in_shape[int(dm)]))
        else:
            lengths.append(1)
    log_sum = sum(math.log2(max(2, L)) for L in lengths)
    butterfly = max(1, n_total) * log_sum
    real_ops = max(1, int(math.ceil(butterfly * 8.0)))
    vec_size = arc_config.vec_config.vec_size_single_repeat.get(d, 256) or 256
    repeats = max(1, math.ceil(real_ops * d.size / vec_size))
    try:
        cycles = arc_config.performance.predict_vector(
            VectorRequest(VecOpType.VADD, d, CycleType.COMPUTING_CYCLES, repeat=repeats)).cycles
    except Exception:
        cycles = repeats * 4
    latency = cycles / arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=int(cycles))
