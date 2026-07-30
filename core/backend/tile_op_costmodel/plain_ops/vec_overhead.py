# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

from core.backend.tile_op_costmodel.tile_op_backend_entity import TileOpEntity
from core.common.entity import CycleType, DType, MemLoc, VecOpType


def estimate_tiles_per_core(tile_op: TileOpEntity) -> int:
    """Estimate the busiest core's tile count using half of UB per tile."""
    ub_size = tile_op.context.arc_config.local_mem[MemLoc.UB]
    tile_budget = ub_size / 2
    core_num = max(1, tile_op.context.core_num)
    operands = tile_op.i_operand + tile_op.o_operand
    if not operands:
        return 1
    workload_bytes = max(
        math.prod(operand.shape) * operand.data_type_str.size
        for operand in operands
    )
    return max(1, math.ceil(workload_bytes / (core_num * tile_budget)))


def tile_overhead_cycles(tile_op: TileOpEntity, vec_inst: VecOpType, dtype: DType) -> int:
    """Return aggregate cycles: one head per core and one interval per tile."""
    arc_config = tile_op.context.arc_config
    core_num = max(1, tile_op.context.core_num)
    cycles = 0
    if tile_op.context.barrier:
        cycles += (
            arc_config.lookup_vec_cycle(vec_inst, dtype, CycleType.INTERVAL_CYCLES)
            * estimate_tiles_per_core(tile_op)
            * core_num
        )
    if tile_op.context.include_head:
        cycles += (
            arc_config.lookup_vec_cycle(vec_inst, dtype, CycleType.HEAD_CYCLES)
            * core_num
        )
    return cycles
