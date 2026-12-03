"""Arch35 host-tiling replay for the DynamicMxQuant tail-axis path."""
from __future__ import annotations

import math
from dataclasses import dataclass


BLOCK_SIZE = 32
SLICE_SIZE_256 = 256
SLICE_SIZE_512 = 512
LOAD_BALANCE_THRESHOLD = 0.75
SOURCE_UB_BYTES = 253_952
RESERVED_UB_BYTES = 2 * 1024


@dataclass(frozen=True)
class DynamicMxQuantA5Tiling:
    input_shape: tuple[int, ...]
    row_num: int
    col_num: int
    slice_size: int
    row_tile_num: int
    col_tile_num: int
    used_core_num: int
    row_normal_block_num: int
    row_tail_len: int
    col_normal_block_num: int
    col_tail_len: int
    max_ub_block_num: int
    ub_col_loop_num: int
    ub_col_normal_block_num: int
    ub_col_tail_block_num: int
    ub_row_loop_num: int
    ub_row_normal_block_num: int
    ub_row_tail_block_num: int
    tiling_key: int = 10

    @property
    def scale_col_num(self) -> int:
        return _ceildiv(_ceildiv(self.col_num, BLOCK_SIZE), 2) * 2


def replay_dynamic_mx_quant_a5_tiling(
    shape: list[int] | tuple[int, ...],
    *,
    total_core_num: int = 64,
    ub_size: int = SOURCE_UB_BYTES,
) -> DynamicMxQuantA5Tiling:
    """Replay ``DynamicMxQuantTailAxisTiling`` for BF16 -> FP4, scaleAlg=0."""

    dims = tuple(int(value) for value in shape)
    if not 1 <= len(dims) <= 7 or any(value <= 0 for value in dims):
        raise ValueError("DynamicMxQuant input must have rank 1..7 and positive dimensions")
    if total_core_num <= 0 or ub_size <= RESERVED_UB_BYTES:
        raise ValueError("AIV core count and source UB size must be positive")

    row_num = math.prod(dims[:-1]) if len(dims) > 1 else 1
    col_num = dims[-1]
    slice_size = SLICE_SIZE_512
    if row_num * _ceildiv(col_num, slice_size) <= total_core_num * LOAD_BALANCE_THRESHOLD:
        slice_size = SLICE_SIZE_256

    row_block_loop_num = row_num
    col_block_loop_num = _ceildiv(col_num, slice_size)
    used_core_num = min(total_core_num, row_block_loop_num * col_block_loop_num) or 1
    row_tile_num, col_tile_num = _auto_tiling(
        row_block_loop_num, col_block_loop_num, used_core_num
    )

    row_normal = _ceildiv(row_block_loop_num, row_tile_num)
    col_normal_slices = _ceildiv(col_block_loop_num, col_tile_num)
    row_tile_num = _ceildiv(row_block_loop_num, row_normal)
    col_tile_num = _ceildiv(col_block_loop_num, col_normal_slices)
    col_normal_blocks = col_normal_slices * slice_size // SLICE_SIZE_256
    used_core_num = row_tile_num * col_tile_num
    row_tail = row_num - row_normal * (row_tile_num - 1)
    col_tail = col_num - col_normal_blocks * SLICE_SIZE_256 * (col_tile_num - 1)

    # BF16 input DB=4 B/element, packed FP4 output DB=1 B/element,
    # max/scale/reciprocal side buffers use 2/1/2 bytes respectively.
    denominator = SLICE_SIZE_256 * (4 + 1) + 8 * 2 * (2 + 1 + 2)
    max_ub_blocks = (ub_size - RESERVED_UB_BYTES) // denominator * 8
    if max_ub_blocks <= 0:
        raise ValueError("source UB is too small for the DynamicMxQuant tail-axis template")

    # The modeled cases use the final column tile.  These are the same formulas
    # used by GetUbParams for that tile; the wrapper rejects non-uniform grids.
    col_32_blocks = _ceildiv(col_tail, BLOCK_SIZE)
    ub_col_loops = _ceildiv(col_32_blocks, max_ub_blocks)
    ub_col_normal = _ceildiv(_ceildiv(col_32_blocks, ub_col_loops), 2) * 2
    ub_col_tail = col_32_blocks - (ub_col_loops - 1) * ub_col_normal
    max_rows_per_ub = max_ub_blocks // ub_col_normal
    if max_rows_per_ub <= 0:
        raise ValueError("one column tile exceeds the source UB block capacity")
    ub_row_loops = _ceildiv(row_normal, max_rows_per_ub)
    ub_row_normal = _ceildiv(row_normal, ub_row_loops)
    ub_row_tail = row_normal - (ub_row_loops - 1) * ub_row_normal

    return DynamicMxQuantA5Tiling(
        input_shape=dims,
        row_num=row_num,
        col_num=col_num,
        slice_size=slice_size,
        row_tile_num=row_tile_num,
        col_tile_num=col_tile_num,
        used_core_num=used_core_num,
        row_normal_block_num=row_normal,
        row_tail_len=row_tail,
        col_normal_block_num=col_normal_blocks,
        col_tail_len=col_tail,
        max_ub_block_num=max_ub_blocks,
        ub_col_loop_num=ub_col_loops,
        ub_col_normal_block_num=ub_col_normal,
        ub_col_tail_block_num=ub_col_tail,
        ub_row_loop_num=ub_row_loops,
        ub_row_normal_block_num=ub_row_normal,
        ub_row_tail_block_num=ub_row_tail,
    )


def _auto_tiling(row_loops: int, col_loops: int, used_cores: int) -> tuple[int, int]:
    cut_set: set[int] = set()
    for m in range(1, math.ceil(math.sqrt(used_cores) + 1)):
        cut_set.add(m)
        cut_set.add(used_cores // m)

    candidates: list[tuple[int, int, int, int]] = []
    for m in sorted(cut_set):
        if m > row_loops:
            continue
        n = max(1, used_cores // m)
        if n > col_loops:
            continue
        row_normal = _ceildiv(row_loops, m)
        col_normal = _ceildiv(col_loops, n)
        delta = row_normal * col_normal
        if m * n == used_cores:
            if row_loops % m == 0 and col_loops % n == 0:
                delta = 0
            elif row_loops % m == 0:
                delta -= row_normal * (col_loops % col_normal)
            elif col_loops % n == 0:
                delta -= (row_loops % row_normal) * col_normal
            else:
                delta -= (row_loops % row_normal) * (col_loops % col_normal)
        candidates.append((m, n, m * n, delta))
    if not candidates:
        raise ValueError("failed to find a DynamicMxQuant split combination")
    candidates.sort(key=lambda item: (item[3], item[1]))
    return candidates[0][0], candidates[0][1]


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


__all__ = ["DynamicMxQuantA5Tiling", "replay_dynamic_mx_quant_a5_tiling"]
