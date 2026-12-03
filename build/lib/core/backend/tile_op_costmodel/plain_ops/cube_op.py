# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math

from core.arch.performance import BandwidthRequest, CubeRequest
from core.backend.theoretical_costmodel.evaluation.snowcat_process.matmul_roofline import MatmulRoofline
from core.backend.theoretical_costmodel.optimizer_algo.ga_optimizer import Optimizer
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency, TileEntity
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common import MemLoc
from core.common.entity import CoreType, CoreUnit, DType
from core.common.tile_op_enum import TileOpCode, TileOpType


def _calculate_best_k0(cube_m, cube_n, dtype_size, k):
    tile_limit_size = 32 * 1024
    for candidate in (256, 128, 64, 32):
        k0 = min(candidate, k)
        if cube_m * k0 * dtype_size <= tile_limit_size and cube_n * k0 * dtype_size <= tile_limit_size:
            return k0
    return min(32, k)


@tile_op_handler(opcode=TileOpCode.GEMM, op_type=TileOpType.PLAIN, version=1)
def plain_gemm_based_on_l1_pipe(tile_op: TileOpEntity) -> TileOpLatency:
    if tile_op.opcode != TileOpCode.GEMM:
        raise Exception(f"not support opcode {tile_op.opcode.name}")

    # 提取左右矩阵，并校验
    lef_tile: TileEntity = tile_op.i_operand[0]
    right_tile: TileEntity = tile_op.i_operand[1]
    # NEXT -- 输入数据位置和精度类型可能不一样
    if lef_tile.buffer_type != MemLoc.L1 or right_tile.buffer_type != MemLoc.L1:
        raise Exception("gemm input should in L1")

    if lef_tile.data_type_str != right_tile.data_type_str:
        raise Exception("gemm input data type should be the same")

    # 提取基础大小（L1 tiling size）
    d_type = lef_tile.data_type_str
    m, k = lef_tile.shape
    kb, n = right_tile.shape
    if tile_op.attrs.get('transpose_a', False):
        m, k = k, m
    if tile_op.attrs.get('transpose_b', False):
        kb, n = n, kb
    elif 'transpose_b' not in tile_op.attrs and kb != k:
        # Preserve legacy direct TileOp calls without explicit layout flags.
        n, kb = right_tile.shape

    if kb != k:
        raise Exception("gemm input shape should be the same")

    arc_config = tile_op.context.arc_config

    k0 = _calculate_best_k0(m, n, d_type.size, k)

    # L1->L0A/L0B staging is the cube's own per-core local load (each AIC has its
    # own L1/L0A/L0B); it does not contend across cores. Price it per-core so the
    # predictor's (bytes_per_core * core_count) does not inflate multi-core matmul.
    core_count = 1
    a_full = arc_config.performance.predict_bandwidth(BandwidthRequest(
        burst=m, burst_len=k * d_type.size, src_mem=MemLoc.L1, dst_mem=MemLoc.L0A,
        core_type=CoreType.AIC, core_count=core_count,
    ))
    b_is_transposed = right_tile.shape == [n, k]
    b_full_burst, b_full_len = (n, k * d_type.size) if b_is_transposed else (k, n * d_type.size)
    b_first_burst, b_first_len = (n, k0 * d_type.size) if b_is_transposed else (k0, n * d_type.size)
    b_full = arc_config.performance.predict_bandwidth(BandwidthRequest(
        burst=b_full_burst, burst_len=b_full_len, src_mem=MemLoc.L1, dst_mem=MemLoc.L0B,
        core_type=CoreType.AIC, core_count=core_count,
    ))
    a_first = arc_config.performance.predict_bandwidth(BandwidthRequest(
        burst=m, burst_len=k0 * d_type.size, src_mem=MemLoc.L1, dst_mem=MemLoc.L0A,
        core_type=CoreType.AIC, core_count=core_count,
    ))
    b_first = arc_config.performance.predict_bandwidth(BandwidthRequest(
        burst=b_first_burst, burst_len=b_first_len, src_mem=MemLoc.L1, dst_mem=MemLoc.L0B,
        core_type=CoreType.AIC, core_count=core_count,
    ))
    copy_time = a_full.latency + b_full.latency
    first_tile_copy_time = a_first.latency + b_first.latency
    compute_time = arc_config.performance.predict_cube(CubeRequest(m, k, n, d_type)).latency
    latency = max(copy_time - first_tile_copy_time, compute_time) + first_tile_copy_time

    data_transfer = {
        (MemLoc.L1, MemLoc.L0A): m * k * d_type.size,
        (MemLoc.L1, MemLoc.L0B): k * n * d_type.size,
    }
    cycles = int(latency * arc_config.clock_freq)
    return TileOpLatency(
        latency=latency,
        unit_latency={CoreUnit.CUBE: compute_time, CoreUnit.AIC_MTE1: copy_time},
        data_transfer=data_transfer,
        cycles=cycles,
        small_pkt_transfer={}
    )


_OPTIM_ITER_NUM = 100
_GA_STAGNATION_GENERATIONS = 10
_GEMM_GA_WARM_START = {}
_GEMM_GA_CURRENT_CASE = {}


def reset_gemm_ga_warm_start():
    """Clear operator-local GEMM GA seeds before processing a new golden."""
    _GEMM_GA_WARM_START.clear()
    _GEMM_GA_CURRENT_CASE.clear()


def begin_gemm_ga_case():
    """Publish the previous case's tilings and start collecting the next set."""
    _GEMM_GA_WARM_START.clear()
    _GEMM_GA_WARM_START.update(_GEMM_GA_CURRENT_CASE)
    _GEMM_GA_CURRENT_CASE.clear()


def _gemm_ga_warm_start_key(tile_op, a_matrix, b_matrix):
    """Match the same logical GEMM position across cases of one operator."""
    return (
        str(getattr(tile_op, "magic", "")),
        str(a_matrix.data_type_str),
        str(b_matrix.data_type_str),
        str(a_matrix.buffer_type),
        str(b_matrix.buffer_type),
        int(tile_op.context.core_num),
    )


def _dtype_default_tiling(arc_config, dtype):
    """Non-search default, in tm/tn/tk order, using the predictor's profile.

    A universal tk=8 charges each INT8 K=8 slice as a K=32 fractal, introducing
    fourfold padding even when the full K dimension is aligned. Use the
    architecture's actual dtype granularity; do not hard-code an INT8 divisor
    or change the cost of explicitly requested sub-fractal tiles.
    """
    # Keep the predictor's existing INT32-emulation convention consistent.
    compute_dtype = DType.INT8 if dtype is DType.INT32 else dtype
    profile = arc_config.performance_models["cube"]["dtypes"][compute_dtype.desc]
    fm, fk, fn = (int(value) for value in profile["fractal"])
    if min(fm, fk, fn) <= 0:
        raise ValueError("Cube fractal dimensions must be positive")
    return [fm, fn, fk, 2, 1, 1, 1]


def _call_matmul_snowcat(tile_op: TileOpEntity, m, k, n, a_matrix, b_matrix):
    matmul = MatmulRoofline(
        input_shapes=[[m, k], [k, n]],
        input_d_type=a_matrix.data_type_str,
        output_d_type=b_matrix.data_type_str,
        arc_config=tile_op.context.arc_config,
        block_dim=tile_op.context.core_num,
        input_mem_locs=[a_matrix.buffer_type, b_matrix.buffer_type],
    )
    step = 32 / a_matrix.data_type_str.size
    param_range = matmul.get_tiling_range(step)

    enable_ga = bool(tile_op.attrs.get("_enable_gemm_ga", True))
    warm_start_used = False
    ga_generations = 0
    if enable_ga:
        warm_start_key = _gemm_ga_warm_start_key(tile_op, a_matrix, b_matrix)
        optimize = Optimizer(
            value_func=matmul.get_roofline,
            params_range=param_range,
            step=[step],
            iter_num=_OPTIM_ITER_NUM,
            initial_solution=_GEMM_GA_WARM_START.get(warm_start_key),
            stagnation_generations=_GA_STAGNATION_GENERATIONS,
        )
        optimize.set_constraint(matmul.tiling_valid)
        best_tiling, _ = optimize.optimize()
        _GEMM_GA_CURRENT_CASE[warm_start_key] = list(best_tiling)
        warm_start_used = optimize.warm_start_used
        ga_generations = optimize.generations_completed
    else:
        requested_tiling = tile_op.attrs.get("_gemm_default_tiling")
        best_tiling = (
            _dtype_default_tiling(tile_op.context.arc_config, a_matrix.data_type_str)
            if requested_tiling is None else list(requested_tiling)
        )
        if not matmul.tiling_valid(best_tiling):
            raise ValueError(
                f"fixed GEMM tiling {best_tiling} exceeds the L1 capacity for "
                f"shape (M,K,N)=({m},{k},{n})"
            )
    core_time, cube_time, gm_time, l2_time, gm_l2_data_size, l2_l1_data_size = \
        matmul.get_roofline(best_tiling)

    data_transfer = {
        (MemLoc.GM, MemLoc.L2): gm_l2_data_size,
        (MemLoc.L2, MemLoc.L1): l2_l1_data_size,
    }

    if a_matrix.buffer_type == MemLoc.L2:
        copy_time = l2_time
    else:
        copy_time = max(gm_time, l2_time)

    return (
        core_time, cube_time, copy_time, data_transfer, best_tiling, enable_ga,
        warm_start_used, ga_generations,
    )


@tile_op_handler(opcode=TileOpCode.GEMM, op_type=TileOpType.PLAIN, version=-1)
def plain_gemm_based_on_snowcat(tile_op: TileOpEntity) -> TileOpLatency:
    if tile_op.opcode != TileOpCode.GEMM:
        raise Exception(f"not support opcode {tile_op.opcode.name}")

    if len(tile_op.i_operand) != 2:
        raise Exception("gemm should have 2 input operand")

    if len(tile_op.o_operand) != 1:
        raise Exception("gemm should have 1 output operand")

    a_matrix, b_matrix = tile_op.i_operand
    c_matrix = tile_op.o_operand[0]

    # Flatten leading dims: A(...,K)→(M,K), B(K,N) or (...,K)→(K,N), C(...,N)→(M,N)
    ma = math.prod(a_matrix.shape[:-1])
    ka = a_matrix.shape[-1]
    nb = b_matrix.shape[-1]
    kb = b_matrix.shape[-2] if len(b_matrix.shape) >= 2 else b_matrix.shape[0]
    mc = math.prod(c_matrix.shape[:-1])
    nc = c_matrix.shape[-1]

    if ka != kb:
        nb = b_matrix.shape[-2] if len(b_matrix.shape) >= 2 else b_matrix.shape[0]
        kb = b_matrix.shape[-1]

    if ka != kb or ma != mc or nb != nc:
        raise Exception(
            f"gemm input shape not match: A{a_matrix.shape} B{b_matrix.shape} C{c_matrix.shape}"
        )

    m, k, n = ma, ka, nb
    core_time, cube_time, copy_time, data_transfer, best_tiling, enable_ga, \
        warm_start_used, ga_generations = \
        _call_matmul_snowcat(tile_op, m, k, n, a_matrix, b_matrix)

    cycles = int(core_time * tile_op.context.arc_config.clock_freq)

    return TileOpLatency(
        latency=core_time,
        unit_latency={
            CoreUnit.CUBE: cube_time,
            CoreUnit.AIC_MTE2: copy_time,
        },
        data_transfer=data_transfer,
        cycles=cycles,
        metadata={
            "tiling": list(best_tiling),
            "ga_enabled": enable_ga,
            "ga_warm_start_used": warm_start_used,
            "ga_generations": ga_generations,
        },
    )


@tile_op_handler(opcode=TileOpCode.MMAD, op_type=TileOpType.PLAIN, version=1)
def plain_mmad(tile_op: TileOpEntity) -> TileOpLatency:
    lef_tile: TileEntity = tile_op.i_operand[0]
    right_tile: TileEntity = tile_op.i_operand[1]
    # NEXT -- 输入数据位置和精度类型可能不一样
    if lef_tile.buffer_type != MemLoc.L0A or right_tile.buffer_type != MemLoc.L0B:
        raise Exception("mmad input should in L0")

    if lef_tile.data_type_str != right_tile.data_type_str:
        raise Exception("mmad input data type should be the same")

    # 提取基础大小（L1 tiling size）
    d_type = lef_tile.data_type_str
    m, k = lef_tile.shape
    kb, n = right_tile.shape
    if tile_op.attrs.get('transpose_a', False):
        m, k = k, m
    if tile_op.attrs.get('transpose_b', False):
        kb, n = n, kb
    elif 'transpose_b' not in tile_op.attrs and kb != k:
        # Preserve legacy direct TileOp calls without explicit layout flags.
        n, kb = right_tile.shape

    if kb != k:
        raise Exception("mmad input shape should be the same")

    arc_config = tile_op.context.arc_config

    prediction = arc_config.performance.predict_cube(CubeRequest(m, k, n, d_type))
    cycles = prediction.cycles
    compute_time = prediction.latency
    return TileOpLatency(latency=compute_time, unit_latency={CoreUnit.CUBE: compute_time}, cycles=cycles)
