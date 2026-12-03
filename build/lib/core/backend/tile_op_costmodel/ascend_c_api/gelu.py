# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""dav-c220 Gelu: gelu_impl.h, GeluFormulas/GeluCalcSimplifiedAvoid.

The explicit scratch size controls the number of calls to the formula, including
its tail. FP16 highPrecision adds a third FP32 buffer and two casts per chunk.
"""
from dataclasses import replace
from math import prod

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api._common import resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode as Op, TileOpType


@tile_op_handler(Op.GELU, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3])
def ascend_c_api_gelu(tile_op: TileOpEntity) -> TileOpLatency:
    if tile_op.attrs.get("high_performance", False):
        raise NotImplementedError("Gelu highPerformance=true requires an unmodeled Reciprocal API")
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError("Gelu requires src, explicit workspace and dst")
    src, scratch = tile_op.i_operand
    dst = tile_op.o_operand[0]
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or dst.data_type_str is not dtype:
        raise ValueError("Gelu requires matching FP16/FP32 src and dst")
    if any(t.buffer_type is not MemLoc.UB for t in (src, scratch, dst)):
        raise ValueError("Gelu requires UB tensors")
    count = resolve_symbolic_int(tile_op.attrs.get("data_size"), tile_op.attrs, "data_size", lo=1, hi=2**31-1)
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("Gelu data_size must be a positive integer")
    if count > min(prod(src.shape), prod(dst.shape)):
        raise ValueError("Gelu data_size exceeds src/dst capacity")
    convert = dtype is DType.FP16 and tile_op.attrs.get("high_precision", False)
    compute_dtype = DType.FP32 if convert else dtype
    buffers = 3 if convert else 2
    tmp_bytes = prod(scratch.shape) * scratch.data_type_str.size
    stack = tmp_bytes // compute_dtype.size // buffers // 32 * 32
    if stack <= 0:
        raise ValueError("Gelu workspace cannot hold one aligned formula chunk")

    instructions = []

    def call(op, inputs=None, output=None, **attrs):
        instructions.extend(lower_api_child(
            tile_op, op, inputs=inputs if inputs is not None else [src],
            outputs=[output if output is not None else dst], attrs=attrs,
            version=1 if op is Op.EXP else None))

    def fence():
        call(Op.PIPE_BARRIER, pipe=CcePipe.PIPE_V)

    call(Op.SET_MASK_COUNT)
    call(Op.SET_VECTOR_MASK, cce_args=[0, stack])
    for offset in range(0, count, stack):
        size = min(stack, count - offset)
        if size != stack:
            call(Op.SET_VECTOR_MASK, cce_args=[0, size])
        x = replace(src, shape=[1, size])
        y = replace(dst, shape=[1, size])
        a = replace(scratch, magic=f"{scratch.magic}:a", data_type_str=compute_dtype, shape=[1, size])
        b = replace(a, magic=f"{scratch.magic}:b")
        c = replace(a, magic=f"{scratch.magic}:conv")

        def vector(op, inputs, output, **attrs):
            call(op, inputs, output, overload="mask", repeat_time=1,
                 is_set_mask=False, count=size, **attrs)
            fence()

        if convert:
            vector(Op.CAST, [x], c, round_mode="CAST_NONE")
            x = c
        vector(Op.MUL, [x, x], a)
        vector(Op.MUL, [x, a], b)
        vector(Op.MULS, [b], a, scalar=0.044715)
        vector(Op.ADD, [x, a], b)
        vector(Op.MULS, [b], a, scalar=1.5957691216057308)
        vector(Op.MINS, [a], b, scalar=0.0)
        vector(Op.EXP, [b], b)
        vector(Op.ABS, [a], a)
        vector(Op.MULS, [a], a, scalar=-1.0)
        vector(Op.EXP, [a], a)
        vector(Op.ADDS, [a], a, scalar=1.0)
        vector(Op.DIV, [x, a], a)
        vector(Op.MUL, [a, b], c if convert else y)
        if convert:
            vector(Op.CAST, [c], y, round_mode="CAST_NONE")
    call(Op.SET_MASK_NORM)
    call(Op.RESET_MASK)
    return evaluate_cce_latency(tile_op, instructions)
