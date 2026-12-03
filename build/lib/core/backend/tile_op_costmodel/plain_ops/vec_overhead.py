# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""Vector-op barrier/head overhead helpers.

移植自 master 的 plain_ops/vec_overhead.py，API 适配 dev_zzh：
- import 路径：tile_op_backend_entity -> entity
- lookup_vec_cycle -> 本文件内联的 _vec_cycles（dev_zzh 的 performance.predict_vector 封装）
"""
import math

from core.backend.tile_op_costmodel.entity import TileOpEntity
from core.common.entity import CycleType, DType, MemLoc, VecOpType
from core.arch.performance import VectorRequest


def _vec_cycles(arc_config, intrinsic: VecOpType, dtype: DType, cycle_type: CycleType, repeat=1) -> int:
    """dev_zzh 的向量周期封装（与 plain_ops/vec_op.py 的 _vec_cycles 同源）。"""
    return arc_config.performance.predict_vector(
        VectorRequest(intrinsic, dtype, cycle_type, repeat=repeat)
    ).cycles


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


def completion_wait_cycles(arc_config, intrinsic, dtype, repeat=1):
    """Residual completion wait after issuing a full-repeat instruction."""
    return max(0.0,
               _vec_cycles(arc_config, intrinsic, dtype, CycleType.COMPLETION_CYCLES, repeat)
               - _vec_cycles(arc_config, intrinsic, dtype, CycleType.COMPUTING_CYCLES, repeat))


def tile_overhead_cycles(tile_op: TileOpEntity, vec_inst: VecOpType, dtype: DType) -> int:
    """Return configured head costs and residual completion waits per tile.

    Plain handlers do not lower a count mask; their repeats use the normal-mask
    completion contract. Count-masked tails are evaluated by the CCE timeline.
    """
    arc_config = tile_op.context.arc_config
    core_num = max(1, tile_op.context.core_num)
    cycles = 0
    if tile_op.context.barrier:
        cycles += (
            completion_wait_cycles(arc_config, vec_inst, dtype)
            * estimate_tiles_per_core(tile_op)
            * core_num
        )
    if tile_op.context.include_head:
        cycles += (
            _vec_cycles(arc_config, vec_inst, dtype, CycleType.HEAD_CYCLES)
            * core_num
        )
    return cycles
