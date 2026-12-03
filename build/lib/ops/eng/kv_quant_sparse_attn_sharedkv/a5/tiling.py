# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Host-tiling replay for the Ascend 950 KvQuantSparseAttnSharedkv kernel."""
from __future__ import annotations

from dataclasses import dataclass


S1_BASE = 64
S2_BASE = 128
Q_HEAD_DIM = 512
KV_PACKED_DIM = 640
KV_DEQUANT_DIM = 512


@dataclass(frozen=True)
class KvQuantSparseAttnSharedkvTiling:
    template_mode: str
    split_g: bool
    g_parts: int
    g_tile: int
    query_groups: int
    ori_tokens: int
    cmp_tokens: int
    ori_tiles: int
    cmp_tiles: int
    total_tiles: int
    active_cv_groups: int
    launch_cv_groups: int
    workspace_payload_bytes: int
    vectorized_sparse_address: bool


def replay_a5_tiling(
    *,
    query_items: int,
    query_heads: int,
    ori_tokens: int,
    cmp_tokens: int,
    has_cmp: bool,
    has_sparse: bool,
    sparse_count: int,
    cmp_max_blocks: int,
    cmp_block_size: int,
    cube_core_num: int,
) -> KvQuantSparseAttnSharedkvTiling:
    """Replay stable host predicates and shape-visible workload counts.

    Runtime ``metadata`` owns the exact per-core range.  The replay therefore
    preserves the host launch topology and total logical work, while mapping
    logical query groups round-robin in the EngineeringOperator.
    """

    template_mode = "SCFA" if has_sparse else "CFA" if has_cmp else "SWA"
    split_g = query_heads > 64
    g_parts = 2 if split_g else 1
    ori_tiles = _ceildiv(ori_tokens, S2_BASE) if ori_tokens else 0
    cmp_tiles = _ceildiv(cmp_tokens, S2_BASE) if cmp_tokens else 0
    total_tiles = ori_tiles + cmp_tiles
    # qSNumInOneBlock = S1_BASE / G.  The supported G values are 64 and 128;
    # Split-G halves 128, so every logical CV group handles one query item.
    query_groups = query_items
    # Host: 3 * 128 * 512 * sizeof(bf16) per AIC, halved for split-G.
    workspace_groups = cube_core_num // g_parts
    if split_g and not workspace_groups:
        raise ValueError("Split-G requires at least two AICs for a shared KV workspace")
    active_cv_groups = min(workspace_groups, query_groups) * g_parts
    payload = 3 * S2_BASE * KV_DEQUANT_DIM * 2 * workspace_groups
    vectorized_bytes = cmp_max_blocks * 4 + sparse_count * 4 + sparse_count * 8
    vectorized_sparse_address = (
        has_sparse
        and cmp_block_size > 0
        and (cmp_block_size & (cmp_block_size - 1)) == 0
        and vectorized_bytes <= 248 * 1024
    )
    if vectorized_sparse_address:
        payload += query_items * sparse_count * 8
    return KvQuantSparseAttnSharedkvTiling(
        template_mode=template_mode,
        split_g=split_g,
        g_parts=g_parts,
        g_tile=_ceildiv(query_heads, g_parts),
        query_groups=query_groups,
        ori_tokens=ori_tokens,
        cmp_tokens=cmp_tokens,
        ori_tiles=ori_tiles,
        cmp_tiles=cmp_tiles,
        total_tiles=total_tiles,
        active_cv_groups=active_cv_groups,
        launch_cv_groups=cube_core_num,
        workspace_payload_bytes=payload,
        vectorized_sparse_address=vectorized_sparse_address,
    )


def _ceildiv(value: int, divisor: int) -> int:
    return (value + divisor - 1) // divisor
