# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/DAV_3510 tiling replay for LightningIndexer arch35."""
from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass


S2_BASE = 128
HEAD_DIM = 128
L0_M_ROWS = 128  # Arch35 M_BASIC_BLOCK_L0, rows per MMAD operand slot.


@dataclass(frozen=True)
class LightningIndexerTiling:
    s1_base: int
    s2_base: int
    m_base: int
    split_m: bool
    trunk_len: int
    sparse_count_align: int
    query_groups: int
    key_tiles: int
    active_cv_groups: int
    launch_cv_groups: int
    launch_aiv_lanes: int
    workspace_payload_bytes: int


def replay_a5_tiling(
    *,
    batch: int,
    q_seq: int,
    key_seq: int,
    heads: int,
    sparse_count: int,
    actual_query_lengths: list[int] | None = None,
    cube_core_num: int,
    vec_core_num: int,
) -> LightningIndexerTiling:
    """Replay constants and branch predicates used by the A5 host/kernel pair.

    ``q_seq`` and ``key_seq`` are shape-envelope lengths. Runtime per-batch
    actual lengths select tails inside the kernel without changing the host
    tiling payload.
    """

    s1_base = 2 if sparse_count > 2048 else 4
    query_lengths = actual_query_lengths or [q_seq] * batch
    query_groups = sum(_ceildiv(length, s1_base) for length in query_lengths)
    key_tiles = _ceildiv(key_seq, S2_BASE)
    if sparse_count > 7168:
        trunk_len = 2048
    elif sparse_count > 5120:
        trunk_len = 4096
    else:
        trunk_len = 8192
    sparse_count_align = _align_up(sparse_count, 256)
    # Host workspace formula: 4 rows * aligned S2 * uint32 * AIC count.
    workspace_payload_bytes = 4 * _align_up(key_seq, S2_BASE) * 4 * cube_core_num
    return LightningIndexerTiling(
        s1_base=s1_base,
        s2_base=S2_BASE,
        m_base=s1_base * heads,
        split_m=heads == 64 and sparse_count <= 2048,
        trunk_len=trunk_len,
        sparse_count_align=sparse_count_align,
        query_groups=query_groups,
        key_tiles=key_tiles,
        active_cv_groups=min(cube_core_num, query_groups),
        launch_cv_groups=cube_core_num,
        launch_aiv_lanes=vec_core_num,
        workspace_payload_bytes=workspace_payload_bytes,
    )


def valid_sparse_count(value: int) -> bool:
    return 1 <= value <= 2048 or (3072 <= value <= 8192 and value % 1024 == 0)


def query_group_ranges(groups: int, cores: int) -> Iterator[range]:
    """Contiguous query groups owned by each active AIC and its two AIVs."""
    active = min(groups, cores)
    if not active:
        return
    count, extra = divmod(groups, active)
    start = 0
    for core in range(active):
        end = start + count + (core < extra)
        yield range(start, end)
        start = end


def pipeline_offsets(
    tiling: LightningIndexerTiling, batch: int, q_seq: int, key_seq: int, heads: int, causal: bool
) -> dict[str, list[int]]:
    """Count completed hardware iterations at each group entry, restarting per core."""
    groups = _ceildiv(q_seq, tiling.s1_base)
    tile_bases = []
    part_bases = []
    query_slots = []
    core_tile_counts = []
    for owned in query_group_ranges(batch * groups, tiling.launch_cv_groups):
        tiles = parts = queries = 0
        for logical in owned:
            start = logical % groups * tiling.s1_base
            end = min(start + tiling.s1_base, q_seq)
            visible = max(0, key_seq - (q_seq - end)) if causal else key_seq
            count = _ceildiv(visible, S2_BASE)
            tile_bases.append(tiles)
            part_bases.append(parts)
            query_slots.append(queries % 2)
            tiles += count
            parts += count * (_ceildiv((end - start) * heads, L0_M_ROWS) if tiling.split_m else 1)
            queries += int(count > 0)
        core_tile_counts.extend([tiles] * len(owned))
    return {
        "TILE_BASES": tile_bases,
        "PART_BASES": part_bases,
        "QUERY_SLOTS": query_slots,
        "CORE_TILE_COUNTS": core_tile_counts,
    }


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


def _align_up(value: int, alignment: int) -> int:
    return _ceildiv(value, alignment) * alignment
