# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""
Theoretical tensor op costmodels — CCE instruction based.

Handlers for TileOpCode that have CCE instructions but were previously
treated as METADATA (no compute cost) or lacked direct mappings.

All handlers use TileOpType.PLAIN with CCE instruction latency model.
"""

import math

from core.common.entity import VecOpType, CycleType, DType, CoreUnit
from core.common.log_format import logging
from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler, TileOpType, TileOpCode

logger = logging.getLogger(__name__)


# ── PERMUTE ─────────────────────────────────────────────────────────────────

# Uses VTRANS (vtranspose) from vec_cycle_910B1.csv
tile_op_to_inst = {
    TileOpCode.PERMUTE: VecOpType.VTRANS,
}


@tile_op_handler(opcode=TileOpCode.PERMUTE, op_type=TileOpType.PLAIN)
def plain_transpose(tile_op: TileOpEntity) -> TileOpLatency:
    """PERMUTE — CCE vtranspose instruction."""
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    input_d_type = input_tile.data_type_str
    repeats = math.ceil(
        math.prod(input_tile.shape) * input_d_type.size
        / arc_config.vec_config.vec_size_single_repeat[input_d_type])
    cycles = arc_config.lookup_vec_cycle(VecOpType.VTRANS, input_d_type, CycleType.COMPUTING_CYCLES)
    cycles *= repeats
    if tile_op.context.barrier:
        cycles += arc_config.lookup_vec_cycle(VecOpType.VTRANS, input_d_type, CycleType.INTERVAL_CYCLES)
    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)


# ── EXPAND / GATHER / PAD ────────────────────────────────────────────────────

# EXPAND: broadcasts by reading src at broadcast indices -> modeled as VCOPY
# GATHER: reads from src at gather indices -> modeled as VCOPY
# PAD: fills padded region with a scalar -> modeled as VCOPY
# ASSEMBLE: cat/diag-style materialization writes the output once.
# STRIDED_SLICE: materialized slicing writes the output once.
# INDEX_PUT: indexed updates/scatter writes the output/update region once.
# Note: VGATHER exists but has no cycle data in vec_cycle_910B1.csv, using VCOPY as proxy

tile_op_to_inst_extra = {
    TileOpCode.EXPAND: VecOpType.VCOPY,
    TileOpCode.GATHER: VecOpType.VCOPY,
    TileOpCode.PAD: VecOpType.VCOPY,
    TileOpCode.ASSEMBLE: VecOpType.VCOPY,
    TileOpCode.STRIDED_SLICE: VecOpType.VCOPY,
    TileOpCode.INDEX_PUT: VecOpType.VCOPY,
}


@tile_op_handler(
    opcode=[
        TileOpCode.EXPAND,
        TileOpCode.GATHER,
        TileOpCode.PAD,
        TileOpCode.ASSEMBLE,
        TileOpCode.STRIDED_SLICE,
        TileOpCode.INDEX_PUT,
    ],
    op_type=TileOpType.PLAIN,
)
def plain_tensor_vec_op(tile_op: TileOpEntity) -> TileOpLatency:
    """Tensor movement style ops modeled as one vector copy over the output."""
    arc_config = tile_op.context.arc_config
    input_tile = tile_op.i_operand[0]
    output_tile = tile_op.o_operand[0]
    input_d_type = input_tile.data_type_str
    # Use output shape (may be larger due to expand/pad)
    total_elements = math.prod(output_tile.shape)
    repeats = math.ceil(
        total_elements * input_d_type.size
        / arc_config.vec_config.vec_size_single_repeat[input_d_type])
    cycles = arc_config.lookup_vec_cycle(VecOpType.VCOPY, input_d_type, CycleType.COMPUTING_CYCLES)
    cycles *= repeats
    if tile_op.context.barrier:
        cycles += arc_config.lookup_vec_cycle(VecOpType.VCOPY, input_d_type, CycleType.INTERVAL_CYCLES)
    latency = cycles / arc_config.clock_freq
    return TileOpLatency(latency=latency, unit_latency={CoreUnit.VEC: latency}, cycles=cycles)
