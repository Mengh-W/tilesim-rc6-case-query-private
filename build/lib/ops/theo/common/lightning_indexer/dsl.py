# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

TQ, Q_HEADS, KV_BLOCKS, KV_BLOCK_SIZE, KV_HEADS, D, TOP_K, BATCH, TABLE_COLS, Q_ROWS, GROUP_SIZE, CANDIDATES, OUT_ROWS, dtype, index_dtype = T.define_symbol(15)

# LightningIndexer 理论下界 DSL（移植自 master cv_fused_op/lightning_indexer.py）。
# 按压缩索引表示逐 paged KV block 打分（一次 gemm），Q 头按组加权归约后排序，
# 取 top-k 索引物化输出。bitsort+sort_indices 以 topk+cast 代理。


@T.prim_func
def lightning_indexer(
    q: T.Tensor((TQ, Q_HEADS, D), dtype),
    index_kv: T.Tensor((KV_BLOCKS, KV_BLOCK_SIZE, KV_HEADS, D), dtype),
    weights: T.Tensor((TQ, Q_HEADS), dtype),
    actual_seq_lengths_query: T.Tensor((BATCH,), index_dtype),
    actual_seq_lengths_kv: T.Tensor((BATCH,), index_dtype),
    block_table: T.Tensor((BATCH, TABLE_COLS), index_dtype),
    out: T.Tensor((TQ, KV_HEADS, TOP_K), index_dtype),
):
    q_matrix = T.compute.view(q, shape=(Q_ROWS, D), dtype=dtype)
    key_matrix = T.compute.view(index_kv, shape=(D, CANDIDATES), dtype=dtype)
    raw_scores = T.compute.gemm(q_matrix, key_matrix, shape=(Q_ROWS, CANDIDATES), dtype=dtype)

    grouped_scores = T.compute.view(raw_scores, shape=(TQ, KV_HEADS, GROUP_SIZE, CANDIDATES), dtype=dtype)
    grouped_weights = T.compute.view(weights, shape=(TQ, KV_HEADS, GROUP_SIZE, 1), dtype=dtype)
    expanded_weights = T.compute.broadcast(grouped_weights, axis=-1,
                                           shape=(TQ, KV_HEADS, GROUP_SIZE, CANDIDATES), dtype=dtype)
    weighted = T.compute.mul(grouped_scores, expanded_weights)
    reduced = T.compute.reduce_sum(weighted, axis=2, shape=(TQ, KV_HEADS, 1, CANDIDATES), dtype=dtype)
    rank_scores = T.compute.view(reduced, shape=(OUT_ROWS, CANDIDATES), dtype=dtype)

    sorted_scores = T.compute.topk(rank_scores, rank_scores)
    sorted_idx = T.compute.cast(sorted_scores, shape=(OUT_ROWS, CANDIDATES), dtype=index_dtype)
    topk_idx = T.compute.view(sorted_idx, shape=(TQ, KV_HEADS, TOP_K), dtype=index_dtype)
    T.copy(topk_idx, out)
