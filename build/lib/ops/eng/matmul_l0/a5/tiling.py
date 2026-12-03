"""Focused Arch35 MatMulV3 host-tiling replay for the BF16 TN subset."""
from __future__ import annotations

import math
from dataclasses import dataclass


_AIC_NUM = 32
_L1 = 512 * 1024
_L0A = 64 * 1024
_L0C = 128 * 1024
_L2 = 192 * 1024 * 1024
_DTYPE_BYTES = 2


@dataclass(frozen=True)
class MatMulV3A5Tiling:
    strategy: str
    kernel_model: str
    full_load: str
    base_m: int
    base_n: int
    base_k: int
    step_k: int
    k_l1: int
    split_k: int
    m_tiles: int
    n_tiles: int
    used_core_num: int
    l0c2out: str


def replay_mat_mul_v3_a5_tiling(m: int, n: int, k: int, aic_num: int = _AIC_NUM) -> MatMulV3A5Tiling:
    """Replay the source decisions used by rank-2 BF16, ND/ND, false/true MatMulV3.

    The priority is K==0, fp32-only TO_MUL/TO_MULTI_MUL, Stream-K, then
    Basic-ASWT.  The public subset here excludes K==0 and FP32, so only the
    latter two branches are reachable.
    """
    if min(m, n, k, aic_num) <= 0:
        raise ValueError("M, N, K and AIC core count must be positive")

    if _stream_k_capable(m, n, k, aic_num):
        m_cnt = _ceildiv(m, 256)
        n_cnt = _ceildiv(n, 256)
        total_mn = m_cnt * n_cnt
        split_k = max(1, aic_num // total_mn)
        single_core_k = _ceildiv(k, split_k)
        max_base_k = _L0A // 2 // _DTYPE_BYTES // 256
        base_k = min(single_core_k, _align_down(max_base_k, 128 // _DTYPE_BYTES))
        step_k = _cal_l1_step(256, 256, base_k, single_core_k)
        return MatMulV3A5Tiling(
            strategy="BASIC_STREAM_K",
            kernel_model="STREAM_K",
            full_load="NONE",
            base_m=min(_align_up(m, 16), 256),
            base_n=min(_align_up(n, 16), 256),
            base_k=base_k,
            step_k=step_k,
            k_l1=base_k * step_k,
            split_k=split_k,
            m_tiles=m_cnt,
            n_tiles=n_cnt,
            used_core_num=min(aic_num, total_mn * split_k),
            l0c2out="ON_THE_FLY",
        )

    base_m, base_n, base_k, cube_param, cube_edge = _rebalance_block(m, n, k, aic_num)
    step_k = _cal_l1_step(base_m, base_n, base_k, k)
    m_tiles = _ceildiv(m, base_m)
    n_tiles = _ceildiv(n, base_n)
    full_load = "NONE"
    if cube_param > cube_edge and n_tiles > aic_num and _aligned(m, 16) * _aligned(k, 16) * 2 <= _L1 * 3 // 4:
        full_load = "A_FULL_LOAD"
    elif cube_param > cube_edge and m_tiles > aic_num and _aligned(n, 16) * _aligned(k, 16) * 2 <= _L1 * 3 // 4:
        full_load = "B_FULL_LOAD"
    return MatMulV3A5Tiling(
        strategy="BASIC_ASWT",
        kernel_model="BASIC",
        full_load=full_load,
        base_m=base_m,
        base_n=base_n,
        base_k=base_k,
        step_k=step_k,
        k_l1=base_k * step_k,
        split_k=1,
        m_tiles=m_tiles,
        n_tiles=n_tiles,
        used_core_num=min(aic_num, m_tiles * n_tiles),
        l0c2out=_l0c2out(m, n, k, base_m, base_n, aic_num),
    )


def _stream_k_capable(m: int, n: int, k: int, aic_num: int) -> bool:
    threshold = max(8192, aic_num * 256 // _DTYPE_BYTES)
    if _align_up(k, 256) < threshold:
        return False
    return _ceildiv(m, 256) * _ceildiv(n, 256) <= aic_num // 2


def _rebalance_block(m: int, n: int, k: int, aic_num: int) -> tuple[int, int, int, float, float]:
    # MatMulV3TilingHelper::GetRebalanceBlock, specialized to BF16 TN/no-bias.
    hbm_bw = 1.65 * aic_num * 31 / 1024
    l2_bw = 1.65 * aic_num * 100 / 1024
    compute_power = 1.65 * 8 * aic_num
    cmr = (m + n) / (m * n)
    l2_usage = max((m + n) * k * 2 / _L2, 1.0)
    cube_edge = l2_bw / compute_power + l2_usage * (1 - l2_bw / hbm_bw) * cmr - (1 + l2_bw / hbm_bw) / k
    base_m_best = min(_align_up(m, 16), 256)
    base_n_best = max(16, min(_align_up(n, 16), _align_down(_L0C // 4 // base_m_best, 16)))
    memory_bound = 1 / base_m_best + 1 / base_n_best > cube_edge
    fixp_edge = m * n * hbm_bw / ((m + n) * l2_bw)
    align_m = 16
    align_n = 128 if k < fixp_edge else 16
    max_m = _max_base(m, k, align_m, memory_bound)
    max_n = _max_base(n, k, align_n, memory_bound)
    base_m = max(16, min(max_m, 256))
    base_n = max(16, min(max_n, _align_down(_L0C // 4 // base_m, align_n)))
    cube_param = 1 / base_m + 1 / base_n
    cube_edge *= 0.85
    balance = _balance_rate(m, n, aic_num, base_m, base_n)
    for cur_m in range(max_m, 0, -align_m):
        cur_max_n = min(max_n, _align_down(_L0C // 4 // cur_m, align_n))
        for cur_n in range(cur_max_n, 0, -align_n):
            cur_param = 1 / cur_m + 1 / cur_n
            cur_balance = _balance_rate(m, n, aic_num, cur_m, cur_n)
            if balance >= 0.9 and cur_param > cube_param and cur_param > cube_edge and cube_edge > 0:
                continue
            cube_cond = cur_param <= cube_edge and cur_balance > balance
            balance_cond = cur_param / cur_balance < cube_param / balance or (
                math.isclose(cur_param / cur_balance, cube_param / balance, abs_tol=1e-9)
                and cur_balance > balance
            )
            if cube_cond or balance_cond:
                if cube_cond:
                    cube_edge = cur_param
                base_m, base_n, cube_param, balance = cur_m, cur_n, cur_param, cur_balance
    base_m = min(_align_up(m, 16), base_m)
    base_n = min(_align_up(n, 16), base_n)
    max_base_k = _L0A // 2 // 2 // max(base_m, base_n)
    k_align = _align_up(k, 16)
    if k_align <= max_base_k:
        base_k = k_align
    elif max_base_k * 2 >= 256:
        base_k = _align_down(max_base_k, 128)
    else:
        base_k = next(value for value in (128, 64, 32, 16) if max_base_k >= value)
    return base_m, base_n, base_k, cube_param, cube_edge


def _max_base(shape: int, k: int, align: int, memory_bound: bool) -> int:
    k_aligned = _align_up(k, 16)
    k_limit = 16 if memory_bound else 64
    min_k_bytes = min(k_limit, k_aligned) * 2
    result = min(_L0A // 2 // min_k_bytes, _L0C // 4 // 16)
    k_inner_align = (256 if memory_bound else 512) // 2
    result = min(result, _L1 // (2 * 2 * 2 * min(k_inner_align, k_aligned)))
    result = min(_align_up(shape, align), _align_down(result, align))
    if shape < align:
        result = min(result, _align_up(shape, 16))
    return result


def _balance_rate(m: int, n: int, cores: int, base_m: int, base_n: int) -> float:
    rounds = _ceildiv(m, base_m) * _ceildiv(n, base_n)
    main_round = _ceildiv(rounds, cores) - 1
    tail_den = rounds - cores * main_round
    tail_split = max(1, cores // tail_den)
    eff_m = m if m <= 16 else base_m
    eff_n = n if n <= 16 else base_n
    if main_round == 0 or eff_m * eff_n // tail_split < 4096:
        return (m * n / cores) / ((main_round + 1) * eff_m * eff_n)
    root = int(math.sqrt(tail_split))
    offset = (tail_split - root * root) // root + 1
    tail_round = 1 / (root * (root + offset - 1))
    return (m * n / cores) / ((main_round + tail_round) * eff_m * eff_n)


def _cal_l1_step(base_m: int, base_n: int, base_k: int, k: int) -> int:
    result_k = 0
    single_mte = 0
    for step in range(1, min(_ceildiv(k, base_k), 8) + 1):
        current = base_k * step
        a_size = base_m * current * 2
        b_size = base_n * current * 2
        if (a_size + b_size) * 2 > _L1 or max(a_size, b_size) * 4 > _L1:
            break
        cond = result_k == 0
        cond |= result_k % 256 != 0 and (current % 128 == 0 or single_mte < 48 * 1024)
        cond |= result_k % 256 == 0 and current % 256 == 0 and single_mte < 48 * 1024
        if cond:
            result_k = current
            single_mte = max(a_size, b_size)
    return max(1, result_k // base_k)


def _l0c2out(m: int, n: int, k: int, base_m: int, base_n: int, cores: int) -> str:
    multi_round = _ceildiv(m, base_m) * _ceildiv(n, base_n) > cores
    unaligned_n = n * 2 % 128 != 0 and n * 2 > 256
    return "ND_FIXPIPE_1_1" if k <= 256 and m >= 256 and multi_round and unaligned_n else "ON_THE_FLY"


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _align_up(value: int, align: int) -> int:
    return _ceildiv(value, align) * align


def _align_down(value: int, align: int) -> int:
    return value // align * align


def _aligned(value: int, align: int) -> int:
    return _align_up(value, align)


__all__ = ["MatMulV3A5Tiling", "replay_mat_mul_v3_a5_tiling"]
