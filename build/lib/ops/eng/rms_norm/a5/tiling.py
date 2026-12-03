# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Replay the reachable RmsNorm host tiling used by the Arch35 kernel."""

from __future__ import annotations

from dataclasses import dataclass


TILING_KEY_NORMAL = 5000
TILING_KEY_SPLIT_D = 2001

UB_USED = 1024
UB_BLOCK_SIZE = 32
VECTOR_LENGTH_FP32 = 64
FLOAT_BYTES = 4
DOUBLE_BUFFER_NUM = 2
X_REDUCE_TMP_NUM = 1
ALIGN_512 = 512
FULL_LOAD_R_MAX = 16384
NDDMA_BETTER_STAGE = 512
QUEUE_NUM = 3
RETAINED_SIZE = 256 * 5 * 4
RETAINED_SIZE_MULTI_N = 256 * 3 * 4
RETAINED_SIZE_1K = 2 * 1024
ROW_FACTOR_SPLIT_D = 64
WORKSPACE_BYTES = 16 * 1024 * 1024 + 256

_DTYPE_BYTES = {"FP16": 2, "BF16": 2, "FP32": 4}
_SUPPORTED_DTYPE_PAIRS = {
    ("FP16", "FP16"),
    ("FP16", "FP32"),
    ("BF16", "BF16"),
    ("BF16", "FP32"),
    ("FP32", "FP32"),
}


def _ceil_div(value: int, divisor: int) -> int:
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    return (value + divisor - 1) // divisor


def _align_up_bytes(elements: int, element_bytes: int, alignment: int) -> int:
    return _ceil_div(elements * element_bytes, alignment) * alignment // element_bytes


def _highest_power_of_two_strictly_below(value: int) -> int:
    if value <= 1:
        raise ValueError(f"value must be greater than one, got {value}")
    return 1 << ((value - 1).bit_length() - 1)


def _reduction_kind(num_col_align: int) -> str:
    if num_col_align <= VECTOR_LENGTH_FP32:
        return "R1"
    if num_col_align <= 2 * VECTOR_LENGTH_FP32:
        return "R2"
    if num_col_align <= VECTOR_LENGTH_FP32 * VECTOR_LENGTH_FP32 * 2:
        return "R3"
    return "R4"


def _split_tail_kind(num_col: int, ub_factor: int) -> str:
    tail = num_col % ub_factor
    if tail == 0:
        return "EXACT"
    if tail <= ub_factor // 2:
        return "SMALL"
    return "LARGE"


def _compute_total_buf_size(
    *,
    buffer_num: int,
    x_bytes: int,
    gamma_bytes: int,
    length: int,
    split: bool,
) -> int:
    queue_bytes = (
        buffer_num * length * x_bytes * 2
        + buffer_num * length * gamma_bytes
        + VECTOR_LENGTH_FP32 * buffer_num * FLOAT_BYTES
    )
    if split:
        temporary_bytes = length * FLOAT_BYTES
        return queue_bytes + temporary_bytes + RETAINED_SIZE
    temporary_bytes = 0 if x_bytes == FLOAT_BYTES else length * FLOAT_BYTES
    return queue_bytes + temporary_bytes + RETAINED_SIZE_MULTI_N


@dataclass(frozen=True)
class RmsNormA5Tiling:
    """Arch35 tiling fields that affect launch, storage, and vector loops."""

    mode: str
    tiling_key: int
    numRow: int
    numCol: int
    xDtype: str
    gammaDtype: str
    numColAlign: int
    blockFactor: int
    lastBlockFactor: int
    useCoreNum: int
    ubFactor: int
    rowFactor: int
    colFoldFactor: int
    ubLoop: int
    colBufferLength: int
    multiNNum: int
    isNddma: int
    reductionKind: str
    splitTailKind: str
    epsilon: float
    avgFactor: float
    workspaceBytes: int = WORKSPACE_BYTES

    @property
    def branch_id(self) -> str:
        algorithm = (
            f"NORMAL_{self.reductionKind}"
            if self.mode == "NORMAL"
            else f"SPLIT_{self.splitTailKind}"
        )
        return f"{algorithm}_{self.xDtype}_{self.gammaDtype}"


def replay_rms_norm_a5_tiling(
    *,
    num_row: int,
    num_col: int,
    x_dtype: str,
    gamma_dtype: str,
    epsilon: float,
    total_core_num: int,
    total_ub_size: int,
) -> RmsNormA5Tiling:
    """Replay ``TilingArch354RmsNorm`` for a non-empty Ascend 950 case."""

    x_dtype = x_dtype.upper()
    gamma_dtype = gamma_dtype.upper()
    if (x_dtype, gamma_dtype) not in _SUPPORTED_DTYPE_PAIRS:
        raise ValueError(
            "RmsNorm A5 supports (FP16,FP16), (FP16,FP32), (BF16,BF16), "
            f"(BF16,FP32), and (FP32,FP32), got ({x_dtype},{gamma_dtype})"
        )
    if num_row <= 0 or num_col <= 0:
        raise ValueError(f"RmsNorm A5 requires positive ROW/COL, got {num_row}/{num_col}")
    if epsilon < 0:
        raise ValueError(f"RmsNorm epsilon must be non-negative, got {epsilon}")
    if total_core_num <= 0:
        raise ValueError(f"AIV core capacity must be positive, got {total_core_num}")
    if total_ub_size <= UB_USED:
        raise ValueError(f"UB size must exceed the {UB_USED}-byte host reserve")

    x_bytes = _DTYPE_BYTES[x_dtype]
    gamma_bytes = _DTYPE_BYTES[gamma_dtype]
    usable_ub_size = total_ub_size - UB_USED

    block_factor = _ceil_div(num_row, total_core_num)
    use_core_num = _ceil_div(num_row, block_factor)
    last_block_factor = num_row - (use_core_num - 1) * block_factor
    avg_factor = 1.0 / float(num_col)

    num_col_align_full = _align_up_bytes(num_col, x_bytes, UB_BLOCK_SIZE)
    col_fold_factor = _highest_power_of_two_strictly_below(num_col_align_full)
    first_vcadd_length = (
        _ceil_div(_ceil_div(col_fold_factor, VECTOR_LENGTH_FP32), UB_BLOCK_SIZE)
        * UB_BLOCK_SIZE
    )
    numerator = usable_ub_size - RETAINED_SIZE_1K - num_col_align_full * gamma_bytes
    denominator = (
        num_col_align_full * x_bytes * 2 * DOUBLE_BUFFER_NUM
        + FLOAT_BYTES * (DOUBLE_BUFFER_NUM + X_REDUCE_TMP_NUM)
        + first_vcadd_length
    )
    normal_ub_factor = numerator // denominator if numerator >= 0 else -1

    if normal_ub_factor >= 1 and num_col_align_full <= FULL_LOAD_R_MAX:
        normal_ub_factor = min(normal_ub_factor, block_factor)
        return RmsNormA5Tiling(
            mode="NORMAL",
            tiling_key=TILING_KEY_NORMAL,
            numRow=num_row,
            numCol=num_col,
            xDtype=x_dtype,
            gammaDtype=gamma_dtype,
            numColAlign=num_col_align_full,
            blockFactor=block_factor,
            lastBlockFactor=last_block_factor,
            useCoreNum=use_core_num,
            ubFactor=normal_ub_factor,
            rowFactor=normal_ub_factor,
            colFoldFactor=col_fold_factor,
            ubLoop=0,
            colBufferLength=0,
            multiNNum=0,
            isNddma=0,
            reductionKind=_reduction_kind(num_col_align_full),
            splitTailKind="",
            epsilon=epsilon,
            avgFactor=avg_factor,
        )

    max_element_bytes = max(x_bytes, gamma_bytes)
    num_col_align_split = _align_up_bytes(num_col, max_element_bytes, ALIGN_512)
    multi_n_total = _compute_total_buf_size(
        buffer_num=DOUBLE_BUFFER_NUM,
        x_bytes=x_bytes,
        gamma_bytes=gamma_bytes,
        length=num_col_align_split,
        split=False,
    )
    multi_n_num = usable_ub_size // multi_n_total

    split_ub_factor = 1
    while _compute_total_buf_size(
        buffer_num=DOUBLE_BUFFER_NUM,
        x_bytes=x_bytes,
        gamma_bytes=gamma_bytes,
        length=split_ub_factor * 2,
        split=True,
    ) < usable_ub_size:
        split_ub_factor *= 2

    ub_loop = 1
    while ub_loop * 2 * split_ub_factor <= num_col:
        ub_loop *= 2

    return RmsNormA5Tiling(
        mode="SPLIT_D",
        tiling_key=TILING_KEY_SPLIT_D,
        numRow=num_row,
        numCol=num_col,
        xDtype=x_dtype,
        gammaDtype=gamma_dtype,
        numColAlign=num_col_align_split,
        blockFactor=block_factor,
        lastBlockFactor=0,
        useCoreNum=use_core_num,
        ubFactor=split_ub_factor,
        rowFactor=ROW_FACTOR_SPLIT_D,
        colFoldFactor=0,
        ubLoop=ub_loop,
        colBufferLength=split_ub_factor,
        multiNNum=multi_n_num,
        isNddma=0 if num_col >= NDDMA_BETTER_STAGE else 1,
        reductionKind="",
        splitTailKind=_split_tail_kind(num_col, split_ub_factor),
        epsilon=epsilon,
        avgFactor=avg_factor,
    )
