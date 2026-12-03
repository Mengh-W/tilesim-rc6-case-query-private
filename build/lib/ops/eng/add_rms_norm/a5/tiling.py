# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Arch35 AddRMSNorm tiling replay.

Mirrors the tiling logic in ``op_host/add_rms_norm_tiling_arch35.cpp`` so that
TileSim can reproduce the same mode selection (NORMAL vs SPLIT_D), block_dim,
and key tiling fields (numColAlign, blockFactor, rowFactor, binAddQuotient,
ubFactor, ubLoop, colBuferLength, isNddma) as the Ascend C kernel.

Source field names are preserved verbatim where possible; Python locals use
snake_case only when required by PEP-8 (documented inline).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

# ── Arch35 constants (from add_rms_norm_tiling_arch35.h) ──────────────────
MODE_NORMAL = 1000
MODE_SPLIT_D = 2000

ULONG_BIT_LEN = 64
FLOAT_PER_REAPEAT = 64          # VL_FP32
FLOAT_BYTE_SIZE = 4
UB_USED = 1024
UB_RESERVE_FOR_RSTDALIGN = 1024
QUE_MODE_NORMAL_NUM = 4         # x1, x2, xOut, y
QUE_NUM = 5                     # x1, x2, gamma, y, x
DOUBLE_BUFFER_NUM = 2
ALING_FACTOR_512 = 512
RETAINED_SIZE = 5120            # 256 * 5 * 4
NDDMA_BETTER_STAGE = 512
NUM_2 = 2

# VL_FP32 = VRegSize / sizeof(float) = 64 on A5/Arch35
VL_FP32 = 64
# ubBlockSize = GetUbBlockSize() = 32 bytes on A5/Arch35
UB_BLOCK_SIZE = 32
# binaryAddElemtMaxLen = VL_FP32 * VL_FP32 * 2 * 2
BINARY_ADD_ELEMT_MAX_LEN = VL_FP32 * VL_FP32 * 2 * 2

_DTYPE_BYTE = {"FP16": 2, "BF16": 2, "FP32": 4}
_DTYPE_KEY = {"FP16": 1, "FP32": 2, "BF16": 3}


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _highest_power_of_two_le(n: int) -> int:
    """binAddQuotient: highest power of 2 <= n; if n is power of 2, return n/2."""
    if n <= 0:
        return 1
    highest = 1 << (n.bit_length() - 1)
    if highest == n:
        return highest // 2
    return highest


def _compute_total_buf_size(
    buffer_num: int, dtype_byte: int, length: int, is_float: bool
) -> int:
    """ComputeTotalBufSize for SPLIT_D ubFactor search (split=true)."""
    que_buf_size = (
        buffer_num * length * dtype_byte * QUE_NUM
        + FLOAT_PER_REAPEAT * buffer_num * FLOAT_BYTE_SIZE
    )
    tmp_buf_size = 0 if is_float else length * 4 * 2
    return que_buf_size + tmp_buf_size + RETAINED_SIZE


@dataclass
class AddRmsNormA5Tiling:
    """Replay result of Arch35 AddRMSNorm tiling.

    Field names mirror the source tiling structs:
    ``AddRMSNormRegbaseRFullLoadTilingData`` (NORMAL) and
    ``AddRMSNormRegbaseTilingData`` (SPLIT_D).
    """

    # Common
    mode: str                       # "NORMAL" or "SPLIT_D"
    tiling_key: int                 # 1000 or 2000
    numRow: int
    numCol: int
    numColAlign: int
    blockFactor: int
    rowFactor: int
    useCoreNum: int
    epsilon: float
    avgFactor: float

    # NORMAL-specific (TilingKey=1000)
    binAddQuotient: int = 0

    # SPLIT_D-specific (TilingKey=2000)
    ubFactor: int = 0
    ubLoop: int = 0
    # Source spelling preserved: ``colBuferLength`` (not colBufferLength).
    colBuferLength: int = 0
    isNddma: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}


def replay_arch35_tiling(
    *,
    num_row: int,
    num_col: int,
    dtype_str: str,
    epsilon: float,
    total_core_num: int,
    total_ub_size: int,
) -> AddRmsNormA5Tiling:
    """Replay Arch35 AddRMSNorm tiling.

    Parameters mirror the source ``CheckTilingInfo`` / ``SetTilingKey`` flow.

    Args:
        num_row: flattened row count (product of all but last dim of x).
        num_col: last dim of x / gamma size.
        dtype_str: "FP16", "BF16", or "FP32".
        epsilon: rstd epsilon.
        total_core_num: AIV core count from platform (``GetCoreNumAiv``).
        total_ub_size: UB size in bytes from platform (``GetCoreMemSize(UB)``).
    """
    dtype_byte = _DTYPE_BYTE[dtype_str]
    is_float = dtype_str == "FP32"
    avg_factor = 1.0 / num_col if num_col > 0 else 1.0

    # ── blockFactor / useCoreNum ────────────────────────────────────────
    num_core = total_core_num
    tile_num = _ceil_div(num_row, num_core)
    block_factor = tile_num  # blockFactor *= tileNum (initial 1)
    use_core_num = _ceil_div(num_row, block_factor)

    # ── numColAlign (mode-dependent, computed after mode decision) ──────
    # NORMAL: align to UB_BLOCK_SIZE
    num_col_align_normal = _ceil_div(num_col * dtype_byte, UB_BLOCK_SIZE) * UB_BLOCK_SIZE // dtype_byte
    # SPLIT_D: align to ALING_FACTOR_512
    num_col_align_split_d = _ceil_div(num_col * dtype_byte, ALING_FACTOR_512) * ALING_FACTOR_512 // dtype_byte

    # ── binAddQuotient (NORMAL only) ────────────────────────────────────
    bin_add_quotient = _highest_power_of_two_le(num_col_align_normal)
    bin_add_quotient_loop = _ceil_div(bin_add_quotient, VL_FP32)
    ub_fp32 = UB_BLOCK_SIZE // FLOAT_BYTE_SIZE  # 8
    bin_add_buffer_oneline = _ceil_div(bin_add_quotient_loop, ub_fp32) * ub_fp32

    # ── NORMAL feasibility check ────────────────────────────────────────
    ub_size = total_ub_size - UB_USED
    tmp_size_normal = ub_size - UB_RESERVE_FOR_RSTDALIGN - num_col_align_normal * dtype_byte
    row_factor_normal = 0
    if tmp_size_normal > 0 and num_col_align_normal <= BINARY_ADD_ELEMT_MAX_LEN:
        denom = (
            num_col_align_normal * dtype_byte * DOUBLE_BUFFER_NUM * QUE_MODE_NORMAL_NUM
            + num_col_align_normal * FLOAT_BYTE_SIZE
            + FLOAT_BYTE_SIZE * (DOUBLE_BUFFER_NUM + 1)
            + bin_add_buffer_oneline * FLOAT_BYTE_SIZE
        )
        if denom > 0:
            row_factor_normal = tmp_size_normal // denom

    if row_factor_normal >= 1:
        # ── NORMAL / RFullLoad path (TilingKey=1000) ────────────────────
        row_factor = min(row_factor_normal, block_factor)
        return AddRmsNormA5Tiling(
            mode="NORMAL",
            tiling_key=MODE_NORMAL,
            numRow=num_row,
            numCol=num_col,
            numColAlign=num_col_align_normal,
            blockFactor=block_factor,
            rowFactor=row_factor,
            useCoreNum=use_core_num,
            epsilon=epsilon,
            avgFactor=avg_factor,
            binAddQuotient=bin_add_quotient,
        )

    # ── SPLIT_D path (TilingKey=2000) ───────────────────────────────────
    row_factor = FLOAT_PER_REAPEAT  # 64
    ub_factor = 1
    while _compute_total_buf_size(DOUBLE_BUFFER_NUM, dtype_byte, ub_factor * 2, is_float) < ub_size:
        ub_factor *= 2

    ub_loop = 1
    while ub_loop * 2 * ub_factor <= num_col:
        ub_loop *= 2

    col_bufer_length = ub_factor  # source spelling: colBuferLength
    is_nddma = 0 if num_col >= NDDMA_BETTER_STAGE else 1

    return AddRmsNormA5Tiling(
        mode="SPLIT_D",
        tiling_key=MODE_SPLIT_D,
        numRow=num_row,
        numCol=num_col,
        numColAlign=num_col_align_split_d,
        blockFactor=block_factor,
        rowFactor=row_factor,
        useCoreNum=use_core_num,
        epsilon=epsilon,
        avgFactor=avg_factor,
        ubFactor=ub_factor,
        ubLoop=ub_loop,
        colBuferLength=col_bufer_length,
        isNddma=is_nddma,
    )
