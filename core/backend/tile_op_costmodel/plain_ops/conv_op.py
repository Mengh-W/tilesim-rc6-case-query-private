# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
Conv tileop costmodel (THEO / PLAIN).

- CONV2D / CONV3D (标准 1d/2d/3d, 含 grouped): AIC cube, im2col+GEMM
- CONV_TRANSPOSE2D (转置): AIC cube, im2col 角色互换
- CONV_DEPTHWISE (groups==C_in): AIV vec, 用 MUL+ADD 拼一个 MAC (Ascend vec 无 MAC 指令)

roofline = max(计算时间, 访存时间)。
计算量 MACs = N·C·∏spatial·(C_in/groups)·∏kernel; 访存 = input+weight+output (GM, 输入按1×复用)。
"""
import math

from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import MemLoc, VecOpType, CycleType, CoreUnit
from core.common.tile_op_enum import TileOpCode, TileOpType


def _prod(xs):
    p = 1
    for x in xs:
        p *= int(x)
    return p


def _mem_bytes(inp, wt, out):
    d = inp.data_type_str
    return (_prod(inp.shape) + _prod(wt.shape) + _prod(out.shape)) * d.size


def _mem_time(arc, core_num, mem_bytes, dst):
    bw, _ = arc.lookup_bw(MemLoc.GM, dst, core_num)
    return mem_bytes / (bw * core_num)


def _cube_compute_time(arc, m, k, n, d, core_num):
    basic_m, basic_k, basic_n = arc.cube_config.cube_throughput.get(d)
    rep = arc.cube_config.cube_repeat_cycles.get(d)
    repeats = math.ceil(m / basic_m) * math.ceil(k / basic_k) * math.ceil(n / basic_n)
    # 总工作分摊到 core_num 个 cube 核并行
    return repeats * rep / (arc.clock_freq * max(1, core_num))


def _vec_muladd_time(arc, macs, d):
    """depthwise: 每个 MAC = 1条MUL + 1条ADD (vec 无 MAC 指令). 返回 (compute_time, cycles)."""
    vec = arc.vec_config
    repeats = math.ceil(macs * d.size / vec.vec_size_single_repeat[d])
    mul_c = arc.lookup_vec_cycle(VecOpType.VMUL, d, CycleType.COMPUTING_CYCLES) * repeats
    add_c = arc.lookup_vec_cycle(VecOpType.VADD, d, CycleType.COMPUTING_CYCLES) * repeats
    cycles = mul_c + add_c
    return cycles / arc.clock_freq, cycles


# ---------------- 标准 conv (cube, im2col+GEMM), CONV2D/CONV3D 同公式 rank 泛化 ----------------
@tile_op_handler(opcode=[TileOpCode.CONV2D, TileOpCode.CONV3D], op_type=TileOpType.PLAIN)
def plain_conv(tile_op: TileOpEntity) -> TileOpLatency:
    inp, wt, out = tile_op.i_operand[0], tile_op.i_operand[1], tile_op.o_operand[0]
    arc = tile_op.context.arc_config
    cn = tile_op.context.core_num
    d = inp.data_type_str
    c_in = int(inp.shape[1]); c_out = int(out.shape[1])
    groups = c_in // int(wt.shape[1])
    kernel = list(wt.shape[2:]); out_sp = list(out.shape[2:])
    k_eff = (c_in // groups) * _prod(kernel)
    m, n = c_out, int(inp.shape[0]) * _prod(out_sp)
    compute = _cube_compute_time(arc, m, k_eff, n, d, cn)
    mem = _mem_bytes(inp, wt, out)
    mt = _mem_time(arc, cn, mem, MemLoc.L1)
    lat = max(compute, mt)
    return TileOpLatency(lat, cycles=lat * arc.clock_freq,
                         unit_latency={CoreUnit.CUBE: compute, CoreUnit.AIC_MTE2: mt},
                         data_transfer={(MemLoc.GM, MemLoc.L1): mem})


# ---------------- 转置 conv (cube, 角色互换) ----------------
@tile_op_handler(opcode=TileOpCode.CONV_TRANSPOSE2D, op_type=TileOpType.PLAIN)
def plain_conv_transpose(tile_op: TileOpEntity) -> TileOpLatency:
    inp, wt, out = tile_op.i_operand[0], tile_op.i_operand[1], tile_op.o_operand[0]
    arc = tile_op.context.arc_config
    cn = tile_op.context.core_num
    d = inp.data_type_str
    c_in = int(inp.shape[1]); c_out = int(out.shape[1])
    # weight = [C_in, C_out/groups, *kernel]
    groups = c_out // int(wt.shape[1])
    kernel = list(wt.shape[2:]); in_sp = list(inp.shape[2:])
    k_eff = (c_out // groups) * _prod(kernel)
    m, n = c_in, int(inp.shape[0]) * _prod(in_sp)
    compute = _cube_compute_time(arc, m, k_eff, n, d, cn)
    mem = _mem_bytes(inp, wt, out)
    mt = _mem_time(arc, cn, mem, MemLoc.L1)
    lat = max(compute, mt)
    return TileOpLatency(lat, cycles=lat * arc.clock_freq,
                         unit_latency={CoreUnit.CUBE: compute, CoreUnit.AIC_MTE2: mt},
                         data_transfer={(MemLoc.GM, MemLoc.L1): mem})


# ---------------- depthwise conv (vec, MUL+ADD) ----------------
@tile_op_handler(opcode=TileOpCode.CONV_DEPTHWISE, op_type=TileOpType.PLAIN)
def plain_conv_depthwise(tile_op: TileOpEntity) -> TileOpLatency:
    # depthwise 走 _process_vec_op: 内存(GM->UB copy-in)由 vec_op 自带 _calc_copy_time 处理,
    # 这里只返回 VEC 计算时间 (单核, vec_op 会 /aiv_core 并行). Ascend vec 无 MAC -> MUL+ADD.
    inp, wt, out = tile_op.i_operand[0], tile_op.i_operand[1], tile_op.o_operand[0]
    arc = tile_op.context.arc_config
    d = inp.data_type_str
    c_out = int(out.shape[1])
    out_sp = list(out.shape[2:]); kernel = list(wt.shape[2:])
    macs = int(inp.shape[0]) * c_out * _prod(out_sp) * _prod(kernel)   # groups=C_in -> C_in/g=1
    compute, cyc = _vec_muladd_time(arc, macs, d)
    return TileOpLatency(compute, cycles=cyc,
                         unit_latency={CoreUnit.VEC: compute})
