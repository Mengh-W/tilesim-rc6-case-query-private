"""Arch22 tiling constants used by QuantLightningIndexer on Atlas A3."""
from __future__ import annotations

from dataclasses import dataclass


M_BASE_SIZE = 256
S2_BASE_SIZE = 2048
HEAD_DIM = 128
L0_M_SIZE = 128
L0_N_SIZE = 128
BASE_TOPK = 2048


@dataclass(frozen=True)
class QuantLightningIndexerTiling:
    """Uniform-length arch22 base-block/core split replay."""

    s1_base: int
    s2_base: int
    query_groups: int
    key_tiles: int
    fragments_per_query_group: int
    key_tiles_per_fragment: int
    needs_ld: bool
    active_cv_groups: int
    mm1_workspace_bytes_per_core: int
    weight_workspace_bytes_per_core: int


def replay_arch22_tiling(
    *,
    batch: int,
    query_seq: int,
    key_seq: int,
    query_heads: int,
    available_cv_groups: int,
) -> QuantLightningIndexerTiling:
    """Replay the fixed arch22 basic blocks for a uniform-length batch.

    ``SplitCore`` partitions the flattened ``(batch, query-group, S2 tile)``
    domain evenly for the comparison cases.  A query group split across more
    than one fragment is marked for the vector ``ProcessLD`` merge stage.
    """

    if min(batch, query_seq, key_seq, query_heads, available_cv_groups) <= 0:
        raise ValueError("QuantLightningIndexer tiling dimensions must be positive")
    s1_base = _ceildiv(M_BASE_SIZE, query_heads)
    query_groups = batch * _ceildiv(query_seq, s1_base)
    key_tiles = _ceildiv(key_seq, S2_BASE_SIZE)
    total_base_blocks = query_groups * key_tiles
    active_cv_groups = min(available_cv_groups, total_base_blocks)
    key_tiles_per_fragment, remainder = divmod(total_base_blocks, active_cv_groups)
    if remainder or key_tiles % key_tiles_per_fragment:
        raise NotImplementedError(
            "arch22 uneven base-block/core partitions require metadata-exact fragment replay"
        )
    fragments_per_query_group = key_tiles // key_tiles_per_fragment
    if fragments_per_query_group > 2:
        raise NotImplementedError("arch22 ProcessLD replay currently supports at most two fragments per query group")
    return QuantLightningIndexerTiling(
        s1_base=s1_base,
        s2_base=S2_BASE_SIZE,
        query_groups=query_groups,
        key_tiles=key_tiles,
        fragments_per_query_group=fragments_per_query_group,
        key_tiles_per_fragment=key_tiles_per_fragment,
        needs_ld=fragments_per_query_group > 1,
        active_cv_groups=active_cv_groups,
        # quant_lightning_indexer_kernel.h: double-buffered FP32 MM1 output.
        mm1_workspace_bytes_per_core=2 * s1_base * S2_BASE_SIZE * 4,
        # [2, M_BASE_SIZE, BLOCK_CUBE] half weight workspace.
        weight_workspace_bytes_per_core=2 * M_BASE_SIZE * 16 * 2,
    )


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor


__all__ = [
    "BASE_TOPK",
    "HEAD_DIM",
    "L0_M_SIZE",
    "L0_N_SIZE",
    "M_BASE_SIZE",
    "QuantLightningIndexerTiling",
    "S2_BASE_SIZE",
    "replay_arch22_tiling",
]
