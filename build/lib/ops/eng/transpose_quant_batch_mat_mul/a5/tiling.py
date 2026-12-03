"""Focused Arch35 host-tiling replay for MXFP8 TransposeQuantBatchMatMul."""
from __future__ import annotations

from dataclasses import dataclass


_L1_BYTES = 512 * 1024
_BASE_MN = 256
_BASE_K = 128
_MX_GROUP = 32
_MX_PAIR = 2
_DB = 2


@dataclass(frozen=True)
class TransposeQuantBatchMatMulMxTiling:
    base_m: int
    base_n: int
    base_k: int
    step_k: int
    depth_a1: int
    depth_b1: int
    k_l1: int
    m_tiles: int
    n_tiles: int
    k_l1_tiles: int
    used_core_num: int
    scale_factor_a: int
    scale_factor_b: int


def replay_tqbmm_mxfp8_tiling(
    batch: int, m: int, n: int, k: int, aic_core_num: int
) -> TransposeQuantBatchMatMulMxTiling:
    """Replay the BASE template selected by the Arch35 host for the public MX case."""
    if min(batch, m, n, k, aic_core_num) <= 0:
        raise ValueError("B, M, N, K and AIC core count must be positive")
    if k % 64:
        raise ValueError("MXFP8 K must be divisible by 64")

    base_m = _align_up(min(m, _BASE_MN), 16)
    base_n = _align_up(min(n, _BASE_MN), 16)
    base_k = _align_up(min(k, _BASE_K), 64)
    base_a = base_m * base_k
    base_b = base_n * base_k
    scale_k = _align_up(_ceildiv(base_k, _MX_GROUP), _MX_PAIR)
    base_scale_a = scale_k * base_m
    base_scale_b = scale_k * base_n
    base_l1 = base_a + base_b + base_scale_a + base_scale_b

    depth_init = _initial_depth(_L1_BYTES, base_l1)
    left = _L1_BYTES - depth_init * base_l1
    depth_a_second = _secondary_depth(left, (base_a + base_scale_a) * depth_init, depth_init, base_k)
    depth_b_second = _secondary_depth(left, (base_b + base_scale_b) * depth_init, depth_init, base_k)
    depth_a = max(depth_a_second, depth_b_second)
    depth_b = depth_a
    if depth_a * base_l1 > _L1_BYTES:
        depth_a = depth_a_second if depth_a_second >= depth_b_second else depth_init
        depth_b = depth_b_second if depth_a_second < depth_b_second else depth_init

    step_a = min(4, max(depth_a // _DB, 1), _ceildiv(k, base_k))
    step_b = min(4, max(depth_b // _DB, 1), _ceildiv(k, base_k))
    if step_a > step_b:
        step_a = max(step_b, step_a // step_b * step_b)
    if step_b > step_a:
        step_b = max(step_a, step_b // step_a * step_a)
    step_k = min(step_a, step_b)
    depth_a = step_a * _DB
    depth_b = step_b * _DB

    scale_factor_a = _scale_factor(k, step_a, base_k, base_scale_a)
    scale_factor_b = _scale_factor(k, step_b, base_k, base_scale_b)
    m_tiles = _ceildiv(m, base_m)
    n_tiles = _ceildiv(n, base_n)
    return TransposeQuantBatchMatMulMxTiling(
        base_m=base_m,
        base_n=base_n,
        base_k=base_k,
        step_k=step_k,
        depth_a1=depth_a,
        depth_b1=depth_b,
        k_l1=step_k * base_k,
        m_tiles=m_tiles,
        n_tiles=n_tiles,
        k_l1_tiles=_ceildiv(k, step_k * base_k),
        used_core_num=min(aic_core_num, batch * m_tiles * n_tiles),
        scale_factor_a=scale_factor_a,
        scale_factor_b=scale_factor_b,
    )


def _initial_depth(left: int, per_depth: int) -> int:
    depth = 1
    while depth * per_depth < left:
        depth *= 2
    return 1 if depth == 1 else depth // 2


def _secondary_depth(left: int, per_depth: int, depth_init: int, base_k: int) -> int:
    if depth_init > 1 and per_depth > 2 * 32768:
        return depth_init
    scale = left // per_depth
    if depth_init > 1:
        while scale * base_k % 512 and scale * base_k > 512:
            scale -= 1
        if scale * base_k % 512 and scale * base_k >= 256:
            scale = 256 // base_k
        scale = max(scale, 1)
    return depth_init * scale


def _scale_factor(k: int, step_k: int, base_k: int, base_scale: int) -> int:
    maximum = min(32768 // base_scale, 127)
    return min(maximum, max(1, k // (step_k * base_k)))


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _align_up(value: int, align: int) -> int:
    return _ceildiv(value, align) * align


__all__ = ["TransposeQuantBatchMatMulMxTiling", "replay_tqbmm_mxfp8_tiling"]
