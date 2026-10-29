# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Shared bandwidth timing for plain COPY and Ascend C transfer instructions."""

from dataclasses import dataclass, replace

from core.arch.config import ArcConfig
from core.arch.performance import BandwidthRequest
from core.common.entity import CoreType, MemLoc


_LOCAL_MEMORIES = {MemLoc.L1, MemLoc.L0A, MemLoc.L0B, MemLoc.L0C, MemLoc.UB}


@dataclass(frozen=True)
class CopyTiming:
    request: BandwidthRequest
    latency: float
    cycles: float
    bytes_per_core: int


def predict_copy_timing(arc_config: ArcConfig, request: BandwidthRequest) -> CopyTiming:
    """Use COPY's path bandwidth, shared-core contention and L2 hit probability.

    Callers supply the physical transfer extent, including API padding or
    instruction splitting. No instruction-specific startup is added here.
    """
    local = request.src_mem in _LOCAL_MEMORIES and request.dst_mem in _LOCAL_MEMORIES
    request = replace(request, core_count=1 if local else max(request.core_count, 1))
    prediction = arc_config.performance.predict_bandwidth(request)
    clock = arc_config.clock_freq if request.core_type is CoreType.AIC else arc_config.aiv_clock_freq
    return CopyTiming(
        request=request,
        latency=prediction.latency,
        cycles=prediction.latency * clock,
        bytes_per_core=prediction.total_bytes // request.core_count,
    )
