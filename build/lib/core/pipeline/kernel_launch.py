# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

"""提供 kernel_launch 相关实现。"""
from core.common import BackendType
from core.common.backend_config import BackendConfig, ResolvedBackend, resolve_backend
from core.pipeline.basic_operator import OperatorResult


def _backend_parts(backend):
    """Return (arc_config, aic_core_num, aiv_core_num) from either backend kind.

    新架构传 ResolvedBackend（含 resolved hardware 与核数折算结果）；
    旧调用传 BackendConfig（target 或 accelerator 路径），统一经
    resolve_backend 解析出 arc_config 与折算后的核数。
    """
    if not hasattr(backend, "hardware"):
        backend = resolve_backend(backend)
    hw = backend.hardware
    return (
        hw.config,
        getattr(backend, "aic_core_num", 0) or 0,
        getattr(backend, "aiv_core_num", 0) or 0,
    )


def record_kernel_launch_overhead(
        result: OperatorResult,
        backend_config,
        backend_type: BackendType,
) -> OperatorResult:
    """记录kernel launch overhead相关内容。"""
    if backend_type not in (BackendType.ENG, BackendType.THEO):
        return result

    arc_config, aic_core_num, aiv_core_num = _backend_parts(backend_config)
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

    aic_blocks = aic_core_num or arc_config.core_config.cube_core_num
    aiv_blocks = aiv_core_num or arc_config.core_config.vec_core_num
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
    """处理 `finalize_kernel_launch_overhead` 的职责。"""
    if backend_type not in (BackendType.ENG, BackendType.THEO):
        return result
    # Direct PyTorch evaluation finalizes before returning, while the legacy
    # service finalizes every handler at its own boundary.  Charge once in both
    # routes.
    if getattr(result, "_kernel_launch_finalized", False):
        return result
    result.kernel_body_latency = result.latency
    result.latency += result.kernel_launch_overhead
    result._kernel_launch_finalized = True
    return result
