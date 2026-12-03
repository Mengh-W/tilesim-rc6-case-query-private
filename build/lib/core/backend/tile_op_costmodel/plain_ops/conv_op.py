# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
Conv tileop costmodel (THEO / PLAIN), migrated from gamma and adapted to the
current TileSim performance API (predict_cube / predict_bandwidth / predict_vector).

- CONV2D / CONV3D (standard 1d/2d/3d, incl. grouped): AIC cube, im2col+GEMM proxy
- CONV_TRANSPOSE2D: AIC cube, role-swapped im2col
- CONV_DEPTHWISE (groups == C_in): AIV vec, MUL+ADD (Ascend vec has no MAC)

roofline = max(compute_time, memory_time).
compute MACs = N * C_out * prod(spatial) * (C_in/groups) * prod(kernel)
memory      = input + weight + output (GM -> L1 read, L1 -> GM write)
"""

import math

from core.arch.performance import BandwidthRequest, CubeRequest, VectorRequest
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common import MemLoc
from core.common.entity import VecOpType, CycleType, CoreUnit, CoreType, DType
from core.common.tile_op_enum import TileOpCode, TileOpType


def _prod(xs):
    p = 1
    for x in xs:
        p *= int(x)
    return p


def _mem_bytes(inp, wt, out):
    d = inp.data_type_str
    return (_prod(inp.shape) + _prod(wt.shape) + _prod(out.shape)) * d.size


def _gm_l1_time(arc, core_num, mem_bytes):
    req = BandwidthRequest(
        burst=1, burst_len=mem_bytes,
        src_mem=MemLoc.GM, dst_mem=MemLoc.L1,
        core_type=CoreType.AIC, core_count=max(1, core_num),
    )
    return arc.performance.predict_bandwidth(req).latency


def _cube_compute_time(arc, m, k, n, d):
    return arc.performance.predict_cube(CubeRequest(m, k, n, d)).latency


def _vec_muladd_time(arc, macs, d):
    """depthwise: each MAC = 1 MUL + 1 ADD (vec has no MAC instr)."""
    vec = arc.vec_config
    repeats = math.ceil(macs * d.size / vec.vec_size_single_repeat[d])
    mul_c = arc.performance.predict_vector(
        VectorRequest(VecOpType.VMUL, d, CycleType.COMPUTING_CYCLES, repeat=repeats)).cycles
    add_c = arc.performance.predict_vector(
        VectorRequest(VecOpType.VADD, d, CycleType.COMPUTING_CYCLES, repeat=repeats)).cycles
    cycles = mul_c + add_c
    return cycles / arc.aiv_clock_freq, cycles


@tile_op_handler(opcode=[TileOpCode.CONV2D, TileOpCode.CONV3D], op_type=TileOpType.PLAIN)
def plain_conv(tile_op: TileOpEntity) -> TileOpLatency:
    inp, wt, out = tile_op.i_operand[0], tile_op.i_operand[1], tile_op.o_operand[0]
    arc = tile_op.context.arc_config
    cn = tile_op.context.core_num
    d = inp.data_type_str
    c_in = int(inp.shape[1])
    c_out = int(out.shape[1])
    groups = c_in // int(wt.shape[1])
    kernel = list(wt.shape[2:])
    out_sp = list(out.shape[2:])
    k_eff = (c_in // groups) * _prod(kernel)
    m, n = c_out, int(inp.shape[0]) * _prod(out_sp)
    compute = _cube_compute_time(arc, m, k_eff, n, d)
    mem = _mem_bytes(inp, wt, out)
    mt = _gm_l1_time(arc, cn, mem)
    lat = max(compute, mt)
    return TileOpLatency(
        lat, cycles=lat * arc.clock_freq,
        unit_latency={CoreUnit.CUBE: compute, CoreUnit.AIC_MTE2: mt},
        data_transfer={(MemLoc.GM, MemLoc.L1): mem},
    )


@tile_op_handler(opcode=TileOpCode.CONV_TRANSPOSE2D, op_type=TileOpType.PLAIN)
def plain_conv_transpose(tile_op: TileOpEntity) -> TileOpLatency:
    inp, wt, out = tile_op.i_operand[0], tile_op.i_operand[1], tile_op.o_operand[0]
    arc = tile_op.context.arc_config
    cn = tile_op.context.core_num
    d = inp.data_type_str
    c_in = int(inp.shape[1])
    c_out = int(out.shape[1])
    groups = c_out // int(wt.shape[1])
    kernel = list(wt.shape[2:])
    in_sp = list(inp.shape[2:])
    k_eff = (c_out // groups) * _prod(kernel)
    m, n = c_in, int(inp.shape[0]) * _prod(in_sp)
    compute = _cube_compute_time(arc, m, k_eff, n, d)
    mem = _mem_bytes(inp, wt, out)
    mt = _gm_l1_time(arc, cn, mem)
    lat = max(compute, mt)
    return TileOpLatency(
        lat, cycles=lat * arc.clock_freq,
        unit_latency={CoreUnit.CUBE: compute, CoreUnit.AIC_MTE2: mt},
        data_transfer={(MemLoc.GM, MemLoc.L1): mem},
    )


@tile_op_handler(opcode=TileOpCode.CONV_DEPTHWISE, op_type=TileOpType.PLAIN)
def plain_conv_depthwise(tile_op: TileOpEntity) -> TileOpLatency:
    inp, wt, out = tile_op.i_operand[0], tile_op.i_operand[1], tile_op.o_operand[0]
    arc = tile_op.context.arc_config
    d = inp.data_type_str
    c_out = int(out.shape[1])
    out_sp = list(out.shape[2:])
    kernel = list(wt.shape[2:])
    # groups == C_in  ->  C_in/g == 1
    macs = int(inp.shape[0]) * c_out * _prod(out_sp) * _prod(kernel)
    compute, cyc = _vec_muladd_time(arc, macs, d)
    return TileOpLatency(compute, cycles=cyc, unit_latency={CoreUnit.VEC: compute})
