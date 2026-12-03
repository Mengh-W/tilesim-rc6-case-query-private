# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Approximate PLAIN costs for indexed reduction and channel extraction.

These models preserve separate MIR outputs and use existing vector profiles.
They are algorithmic estimates, not calibrated compiler instruction sequences.
"""
import math
from dataclasses import replace

from core.arch.performance import VectorRequest
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.plain_ops.range_op import plain_range_a2a3
from core.backend.tile_op_costmodel.plain_ops.vec_op import plain_reduce_op_based_on_cce, plain_simple_op_based_on_cce
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.backend.tile_op_costmodel.vector_steps import intrinsic_step, repeat_for_elements, steps_to_latency
from core.common.entity import CoreUnit, CycleType, DType, VecOpType
from core.common.tile_op_enum import TileOpCode, TileOpType


@tile_op_handler(opcode=TileOpCode.DEINTERLEAVE, op_type=TileOpType.PLAIN)
def plain_deinterleave(tile_op: TileOpEntity) -> TileOpLatency:
    """Price one extracted channel as an output-sized vector selection pass."""
    attrs = tile_op.attrs
    if not 0 <= attrs['channel'] < attrs['channel_count']:
        raise ValueError('deinterleave channel outside channel_count')
    dst = tile_op.o_operand[0]
    dtype = dst.data_type_str
    profile = dtype if dtype in {DType.FP16, DType.FP32} else DType.FP32
    # Use the real output width for repeat count, the fitted float VSEL for timing.
    repeats = repeat_for_elements(tile_op.context.arc_config, dtype, math.prod(dst.shape))
    result = steps_to_latency(tile_op, [intrinsic_step('channel extraction', VecOpType.VSEL,
        profile, repeats, 'deinterleave output-sized selection proxy')])
    result.metadata.update(support_level='approx',
        profile_proxy='VSEL per output channel; not a calibrated deinterleave sequence')
    return result


@tile_op_handler(opcode=TileOpCode.REDUCE_MAX_WITH_INDEX, op_type=TileOpType.PLAIN)
def plain_reduce_max_with_index(tile_op: TileOpEntity) -> TileOpLatency:
    """Estimate max, equality/select and leftmost-index reduction separately."""
    if tile_op.attrs.get('tie_break', 'left') != 'left':
        raise ValueError('indexed max currently models leftmost tie breaking only')
    if len(tile_op.i_operand) not in (1, 2) or len(tile_op.o_operand) != 2:
        raise ValueError('indexed max requires one or two inputs and two outputs')
    src = tile_op.i_operand[0]
    indices = tile_op.i_operand[1] if len(tile_op.i_operand) == 2 else None
    index_dtype = tile_op.o_operand[1].data_type_str
    if index_dtype not in {DType.INT32, DType.INT64}:
        raise ValueError('indexed max requires INT32 or INT64 index output')
    if indices is not None and (indices.shape != src.shape or indices.data_type_str != index_dtype):
        raise ValueError('indexed max indices shape/dtype must match source/index output')
    index_words = int(index_dtype.size // DType.INT32.size)
    axis = tile_op.attrs['axis']
    if not 0 <= axis < len(src.shape) or src.shape[axis] <= 0:
        raise ValueError('indexed max requires a nonempty valid reduce axis')
    profile = src.data_type_str if src.data_type_str in {DType.FP16, DType.FP32} else DType.FP32
    value_src = replace(src, data_type_str=profile)
    reduce_attrs = {'axis': axis, 'independent_reductions': True}
    value_cost = plain_reduce_op_based_on_cce(replace(tile_op,
        opcode=TileOpCode.REDUCE_MAX, i_operand=[value_src],
        o_operand=[tile_op.o_operand[0]], attrs=reduce_attrs))
    # FP32 profile stands in for INT32 min-index reduction; MIR index dtype is
    # retained. This is a cost estimate and never computes index values in float.
    index_cost = plain_reduce_op_based_on_cce(replace(tile_op,
        opcode=TileOpCode.REDUCE_MIN, i_operand=[replace(src, data_type_str=DType.FP32)],
        o_operand=[tile_op.o_operand[1]], attrs=reduce_attrs))
    repeats = repeat_for_elements(tile_op.context.arc_config, profile, math.prod(src.shape))
    passes = steps_to_latency(tile_op, [
        intrinsic_step('compare maximum', VecOpType.CMPV_EQ, profile, repeats, 'indexed max proxy'),
        intrinsic_step('select matching indices', VecOpType.VSEL, DType.FP32,
                       repeat_for_elements(tile_op.context.arc_config, index_dtype, math.prod(src.shape)),
                       'indexed max proxy'),
    ])
    # Supplied labels need no position generation. Otherwise price a full
    # source-sized range pass. INT64 index processing uses two INT32 profile
    # words; this remains an approximation, not calibrated integer reduction.
    generation = 0.0
    if indices is None:
        generation = plain_range_a2a3(replace(tile_op, opcode=TileOpCode.RANGE,
            i_operand=[], o_operand=[replace(src, data_type_str=index_dtype)],
            attrs={'start': 0, 'step': 1})).cycles
    cycles = value_cost.cycles + index_words * index_cost.cycles + passes.cycles + generation
    latency = cycles / tile_op.context.arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, cycles=cycles, unit_latency={CoreUnit.VEC: latency},
        metadata={'support_level': 'approx', 'profile_proxy':
                  'max + compare/select + min-index; FP32 profile per 32-bit index word',
                  'indices_source': 'input' if indices is not None else 'generated',
                  'index_bits': int(index_dtype.size * 8), 'index_generation_cycles': generation})


@tile_op_handler(opcode=TileOpCode.TRANSPOSE, op_type=TileOpType.PLAIN, version=1)
def plain_transpose_geometry(tile_op: TileOpEntity) -> TileOpLatency:
    """Account for complete fixed-size transpose tiles, including edge tiles."""
    if tile_op.attrs.get('permutation') is None:
        return plain_simple_op_based_on_cce(tile_op)
    src = tile_op.i_operand[0]
    shape = src.shape
    # Estimate the materialized transpose with 16x16 vector transpose tiles.
    # Unlike an elementwise throughput profile, VTRANS can have zero steady
    # issue slope; each tile still has a nonzero instruction completion cost.
    tiles = (math.prod(shape[:-2]) * math.ceil(shape[-2] / 16) * math.ceil(shape[-1] / 16)
             if len(shape) >= 2 else math.ceil(math.prod(shape) / 256))
    dtype = src.data_type_str if src.data_type_str in {DType.FP16, DType.FP32} else DType.FP32
    cycles = tiles * tile_op.context.arc_config.performance.predict_vector(
        VectorRequest(VecOpType.VTRANS, dtype, CycleType.COMPLETION_CYCLES)).cycles
    latency = cycles / tile_op.context.arc_config.aiv_clock_freq
    return TileOpLatency(latency=latency, cycles=cycles, unit_latency={CoreUnit.VEC: latency},
        metadata={'support_level': 'approx', 'status': 'approximation',
                  'status_reason': '16x16 VTRANS tile completion cost proxy',
                  'profile_proxy': '16x16 VTRANS tile completion cost'})
