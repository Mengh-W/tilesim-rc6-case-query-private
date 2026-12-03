"""Arch35 host-tiling replay for the MXFP4 QuantBatchMatmulV3 subset."""
from __future__ import annotations

from dataclasses import dataclass


MX_GROUP = 64
MX_PAIR = 2
CUBE_BLOCK = 16
DEFAULT_BASE_MN = 256
DEFAULT_BASE_K_BYTES = 128
L1_BYTES = 512 * 1024
L0A_BYTES = 64 * 1024


@dataclass(frozen=True)
class QuantBatchMatmulV3MxTiling:
    base_m: int
    base_n: int
    base_k: int
    step_k: int
    k_l1: int
    scale_k_l1: int
    m_tiles: int
    n_tiles: int
    k_l1_tiles: int
    k_l0_tiles: int
    used_core_num: int
    db_l0c: int


def replay_a5_mx_basic_tiling(m: int, n: int, k: int, aic_core_num: int) -> QuantBatchMatmulV3MxTiling:
    """Replay the stable false/true MX basic-API decisions used by the model.

    This is the rank-2, transA=false/transB=true branch.  FP4 occupies half a
    byte, therefore the source's 128-byte default K block is 256 logical K.
    """

    if min(m, n, k, aic_core_num) <= 0:
        raise ValueError("M, N, K and AIC core count must be positive")
    base_m = _align_up(min(m, DEFAULT_BASE_MN), CUBE_BLOCK)
    base_n = _align_up(min(n, DEFAULT_BASE_MN), CUBE_BLOCK)
    base_k = _align_up(min(k, DEFAULT_BASE_K_BYTES * 2), MX_GROUP)

    # BaseBlockCalculator::AdjustBaseBlockDefault, specialized to false/true.
    if _ceildiv(m, base_m) * _ceildiv(n, base_n) < aic_core_num:
        m_core = _ceildiv(m, base_m)
        n_core = _ceildiv(n, base_n)
        if _ceildiv(m, CUBE_BLOCK) < _ceildiv(n, CUBE_BLOCK):
            base_m = _align_up(_ceildiv(m, m_core), CUBE_BLOCK)
            m_core = _ceildiv(m, base_m)
            n_core = max(1, aic_core_num // m_core)
            base_n = _align_up(_ceildiv(n, n_core), CUBE_BLOCK)
        else:
            base_n = _align_up(_ceildiv(n, n_core), CUBE_BLOCK)
            n_core = _ceildiv(n, base_n)
            m_core = max(1, aic_core_num // n_core)
            base_m = _align_up(_ceildiv(m, m_core), CUBE_BLOCK)
        logical_k_capacity = (L0A_BYTES // 2) * 2 // max(base_m, base_n)
        if logical_k_capacity >= MX_GROUP:
            base_k = min(_align_up(k, MX_GROUP), _align_down(logical_k_capacity, MX_GROUP))
            if base_k > 4095:
                base_k = _align_up(base_k // 2, MX_GROUP)

    step_k, scale_k_l1 = _replay_l1_window(base_m, base_n, base_k, k)
    k_l1 = step_k * base_k
    m_tiles = _ceildiv(m, base_m)
    n_tiles = _ceildiv(n, base_n)
    l0c_bytes = base_m * base_n * 4
    return QuantBatchMatmulV3MxTiling(
        base_m=base_m,
        base_n=base_n,
        base_k=base_k,
        step_k=step_k,
        k_l1=k_l1,
        scale_k_l1=scale_k_l1,
        m_tiles=m_tiles,
        n_tiles=n_tiles,
        k_l1_tiles=_ceildiv(k, k_l1),
        k_l0_tiles=_ceildiv(k, base_k),
        used_core_num=min(aic_core_num, m_tiles * n_tiles),
        db_l0c=2 if l0c_bytes * 2 <= 128 * 1024 else 1,
    )


def _replay_l1_window(base_m: int, base_n: int, base_k: int, k: int) -> tuple[int, int]:
    base_a = base_m * base_k // 2
    base_b = base_n * base_k // 2
    base_ab = base_a + base_b
    estimated_scale_k = min(k, 4096)
    scale_base = base_m + base_n
    scale_bytes = scale_base * _ceildiv(estimated_scale_k, MX_GROUP) * MX_PAIR * 2
    depth = 1
    while depth * base_ab + scale_bytes <= L1_BYTES:
        depth *= 2
        k_l1 = depth // 2 * base_k
        if k_l1 > estimated_scale_k:
            estimated_scale_k = k_l1
            scale_bytes = scale_base * _ceildiv(estimated_scale_k, MX_GROUP) * MX_PAIR * 2
    depth = 1 if depth == 1 else depth // 2
    step_k = max(1, min(4, depth // 2, _ceildiv(k, base_k)))

    used_ab = step_k * 2 * (base_a + base_b)
    left = max(0, L1_BYTES - used_ab)
    scale_group_double_buffer = (base_m + base_n) * MX_PAIR * 2
    max_scale_k = left // scale_group_double_buffer * MX_GROUP
    k_l1 = step_k * base_k
    scale_k_l1 = min(max_scale_k, _align_up(k, k_l1))
    scale_k_l1 = max(k_l1, _align_down(scale_k_l1, k_l1))
    return step_k, scale_k_l1


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _align_up(value: int, align: int) -> int:
    return _ceildiv(value, align) * align


def _align_down(value: int, align: int) -> int:
    return value // align * align
