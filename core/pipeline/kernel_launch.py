# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.common import BackendType
from core.common.backend_config import BackendConfig
from core.config.arc_spec import load_arc_config
from core.pipeline.basic_operator import OperatorResult


def record_kernel_launch_overhead(
        result: OperatorResult,
        backend_config: BackendConfig,
        backend_type: BackendType,
) -> OperatorResult:
    """Record configured launch overhead without changing body latency."""
    if backend_type not in (BackendType.ENG, BackendType.THEO):
        return result

    arc_config = load_arc_config(backend_config.accelerator)
    launch_config = arc_config.kernel_launch_overhead
    if launch_config is None:
        return result

    uses_aic = any((
        result.aic_time,
        result.aic_cube_time,
        result.aic_mte1_time,
        result.aic_mte2_time,
        result.aic_fixpipe_time,
    ))
    uses_aiv = any((
        result.aiv_time,
        result.aiv_vec_time,
        result.aiv_mte2_time,
        result.aiv_mte3_time,
    ))

    aic_blocks = backend_config.aic_core_num or arc_config.core_config.cube_core_num
    aiv_blocks = backend_config.aiv_core_num or arc_config.core_config.vec_core_num
    if uses_aic and uses_aiv:
        block_dim = max(aic_blocks, aiv_blocks)
        active_cores = max(
            arc_config.core_config.cube_core_num,
            arc_config.core_config.vec_core_num,
        )
    elif uses_aic:
        block_dim = aic_blocks
        active_cores = arc_config.core_config.cube_core_num
    else:
        # Kernels without component breakdown follow the vector launch width,
        # matching the source model's unknown/AIV fallback.
        block_dim = aiv_blocks
        active_cores = arc_config.core_config.vec_core_num

    charged_blocks = min(max(block_dim, 0), active_cores)
    overhead = launch_config.fixed_us + launch_config.per_block_us * charged_blocks
    result.kernel_launch_overhead += overhead
    return result


def finalize_kernel_launch_overhead(
        result: OperatorResult,
        backend_type: BackendType,
) -> OperatorResult:
    """Apply recorded launch overhead after operator-level post processing."""
    if backend_type not in (BackendType.ENG, BackendType.THEO):
        return result
    result.kernel_body_latency = result.latency
    result.latency += result.kernel_launch_overhead
    return result
