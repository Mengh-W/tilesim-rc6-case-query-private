# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Replay the reachable SwiGlu host tiling used by the Arch35 kernel."""

from __future__ import annotations

from dataclasses import dataclass


TILING_KEY_FP32 = 0
TILING_KEY_FP16 = 1
TILING_KEY_BF16 = 27
TILING_KEY_EMPTY = 100

UB_MIN_BLOCK_SIZE = 32
L2_CACHE_LINE_SIZE = 512
MAX_BLOCK_COUNT = 4095
MAX_BLOCK_LEN = 65535
MAX_STRIDE = 65535
QUEUE_NUM = 3

_DTYPE_BYTES = {"FP16": 2, "BF16": 2, "FP32": 4}
_DTYPE_KEYS = {
    "FP16": TILING_KEY_FP16,
    "BF16": TILING_KEY_BF16,
    "FP32": TILING_KEY_FP32,
}
_TEMP_BUFFER_BYTES_PER_ELEMENT = {"FP16": 8, "BF16": 8, "FP32": 4}


def _ceil_div(value: int, divisor: int) -> int:
    if divisor <= 0:
        raise ValueError(f"divisor must be positive, got {divisor}")
    return (value + divisor - 1) // divisor


def _align_up(value: int, alignment: int) -> int:
    return _ceil_div(value, alignment) * alignment


def _align_down(value: int, alignment: int) -> int:
    return value // alignment * alignment


@dataclass(frozen=True)
class SwiGluA5Tiling:
    """Fields needed to reproduce the Arch35 SwiGlu launch and tile loop."""

    rowLen: int
    colLen: int
    dtype: str
    tiling_key: int
    is32BAligned: int
    isDoubleBuffer: int
    baseRowLen: int
    baseColLen: int
    alignedBaseColLen: int
    rowTileNum: int
    colTileNum: int
    totalTileNum: int
    usedCoreNum: int
    tileNumPerCore: int
    workspaceBytes: int = 16 * 1024 * 1024

    @property
    def branch_id(self) -> str:
        if self.tiling_key == TILING_KEY_EMPTY:
            return "EMPTY"
        copy_kind = "A" if self.is32BAligned else "P"
        return f"{self.dtype}_{copy_kind}_DB{self.isDoubleBuffer}"


@dataclass
class _Candidate:
    max_tile_len: int = 0
    base_row: int = 0
    base_col: int = 0
    total_tiles: int = 0
    base_size: int = 0
    base_tiles: int = 0
    used_cores: int = 0
    tiles_per_core: int = 0


def replay_swi_glu_a5_tiling(
    *,
    row_len: int,
    col_len: int,
    dtype: str,
    total_core_num: int,
    total_ub_size: int,
) -> SwiGluA5Tiling:
    """Replay ``GluSingleTilingCalculator`` for the A5 forward operator.

    Empty tensors are handled before this function by the wrapper because the
    source empty path does not populate the normal tiling fields.
    """

    dtype = dtype.upper()
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"SwiGlu A5 only supports FP16, BF16, and FP32, got {dtype}")
    if row_len <= 0 or col_len <= 0:
        raise ValueError(f"non-empty SwiGlu requires positive ROW/COL, got {row_len}/{col_len}")
    if total_core_num <= 0:
        raise ValueError(f"AIV core capacity must be positive, got {total_core_num}")
    if total_ub_size <= 0:
        raise ValueError(f"UB size must be positive, got {total_ub_size}")

    dtype_bytes = _DTYPE_BYTES[dtype]
    min_block_elements = UB_MIN_BLOCK_SIZE // dtype_bytes
    cache_line_elements = L2_CACHE_LINE_SIZE // dtype_bytes
    is_aligned = int(col_len % min_block_elements == 0)

    def must_use_single_row(base_col: int) -> bool:
        stride_elements = col_len * 2 - base_col
        if is_aligned:
            return stride_elements > MAX_STRIDE * min_block_elements
        return stride_elements * dtype_bytes > MAX_STRIDE

    def save_candidate(candidate: _Candidate, base_row: int, base_col: int) -> None:
        if base_row <= 0 or base_col <= 0:
            return
        total_tiles = _ceil_div(row_len, base_row) * _ceil_div(col_len, base_col)
        used_cores = min(total_tiles, total_core_num)
        base_size = base_row * base_col
        base_tiles = (row_len // base_row) * (col_len // base_col)
        better = (
            candidate.total_tiles == 0
            or used_cores > candidate.used_cores
            or (used_cores == candidate.used_cores and total_tiles < candidate.total_tiles)
            or (
                used_cores == candidate.used_cores
                and total_tiles == candidate.total_tiles
                and base_size > candidate.base_size
            )
            or (
                used_cores == candidate.used_cores
                and total_tiles == candidate.total_tiles
                and base_size == candidate.base_size
                and base_tiles > candidate.base_tiles
            )
        )
        if better:
            candidate.base_row = base_row
            candidate.base_col = base_col
            candidate.total_tiles = total_tiles
            candidate.base_size = base_size
            candidate.base_tiles = base_tiles
            candidate.used_cores = used_cores
            candidate.tiles_per_core = _ceil_div(total_tiles, used_cores)

    def calculate(buffer_num: int) -> _Candidate:
        bytes_per_element = (
            buffer_num * QUEUE_NUM * dtype_bytes
            + _TEMP_BUFFER_BYTES_PER_ELEMENT[dtype]
        )
        candidate = _Candidate(
            max_tile_len=_align_down(total_ub_size // bytes_per_element, min_block_elements)
        )
        if candidate.max_tile_len <= 0:
            raise ValueError("A5 UB is too small for one SwiGlu vector block")

        base_col = min(col_len, candidate.max_tile_len)
        if is_aligned:
            base_col = min(base_col, MAX_BLOCK_LEN)
        else:
            base_col = min(base_col, MAX_BLOCK_LEN // dtype_bytes)
        if base_col < col_len and base_col > cache_line_elements:
            base_col = _align_down(base_col, cache_line_elements)

        if must_use_single_row(base_col):
            save_candidate(candidate, 1, base_col)
            return candidate

        max_base_row = min(row_len, MAX_BLOCK_COUNT)
        while True:
            padded_base_col = _align_up(base_col, min_block_elements)
            base_row = min(candidate.max_tile_len // padded_base_col, max_base_row)
            if base_row < 1 or (base_row > 1 and must_use_single_row(base_col)):
                break

            tail_col = col_len % base_col
            valid_tail = not (
                tail_col == 0 or (base_row > 1 and must_use_single_row(tail_col))
            )
            if tail_col == 0 or valid_tail:
                save_candidate(candidate, base_row, base_col)

            if base_col <= cache_line_elements or base_row >= max_base_row:
                break
            if base_col % cache_line_elements == 0:
                base_col -= cache_line_elements
            else:
                base_col = _align_down(base_col, cache_line_elements)

        if candidate.total_tiles == 0:
            raise ValueError("unable to find a legal SwiGlu A5 base tile")
        return candidate

    double_buffer = calculate(2)
    selected = double_buffer
    buffer_num = 2
    if double_buffer.tiles_per_core == 2:
        single_buffer = calculate(1)
        if (
            single_buffer.tiles_per_core == 1
            and single_buffer.used_cores >= double_buffer.used_cores
        ):
            selected = single_buffer
            buffer_num = 1

    row_tiles = _ceil_div(row_len, selected.base_row)
    col_tiles = _ceil_div(col_len, selected.base_col)
    return SwiGluA5Tiling(
        rowLen=row_len,
        colLen=col_len,
        dtype=dtype,
        tiling_key=_DTYPE_KEYS[dtype],
        is32BAligned=is_aligned,
        isDoubleBuffer=buffer_num,
        baseRowLen=selected.base_row,
        baseColLen=selected.base_col,
        alignedBaseColLen=_align_up(selected.base_col, min_block_elements),
        rowTileNum=row_tiles,
        colTileNum=col_tiles,
        totalTileNum=row_tiles * col_tiles,
        usedCoreNum=selected.used_cores,
        tileNumPerCore=selected.tiles_per_core,
    )


def empty_swi_glu_a5_tiling(*, dtype: str, total_core_num: int) -> SwiGluA5Tiling:
    dtype = dtype.upper()
    if dtype not in _DTYPE_BYTES:
        raise ValueError(f"SwiGlu A5 only supports FP16, BF16, and FP32, got {dtype}")
    return SwiGluA5Tiling(
        rowLen=0,
        colLen=0,
        dtype=dtype,
        tiling_key=TILING_KEY_EMPTY,
        is32BAligned=1,
        isDoubleBuffer=0,
        baseRowLen=0,
        baseColLen=0,
        alignedBaseColLen=0,
        rowTileNum=0,
        colTileNum=0,
        totalTileNum=0,
        usedCoreNum=total_core_num,
        tileNumPerCore=0,
        workspaceBytes=0,
    )
