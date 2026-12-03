# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

TQ, TQN, SK, NQ, D, TOP_K, BATCH, BLOCK_TABLE_SIZE = T.define_symbol(8)

# vLLM Quant Lightning Indexer 910B/A3 理论极限 DSL（移植自 master cv_fused_op）。
# AIC: INT8 Q@K^T 累加 L0C，fixpipe 随路 dequant+ReLU 写 L1（以 s_deq 输出
# 参数等效计价 FIXPIPE，字节按输出侧 FP16）；AIV: weights×qScale、kScale
# cast+mul、topk 排序（bitsort 代理）、索引物化 cast 代理、截取 top-k。
# score 以 phantom 输入参数表达 GM workspace 读回；metadata/seq/block_table
# 无消费者，不显式计价（master 同款取舍）。


@T.prim_func
def vllm_quant_lightning_indexer(
    query: T.Tensor((TQN, D), DType.INT8),
    key_access: T.Tensor((D, SK), DType.INT8),
    weights: T.Tensor((TQ, NQ), DType.FP16),
    query_scale: T.Tensor((TQ, NQ), DType.FP16),
    key_scale_access: T.Tensor((TQ, SK), DType.FP16),
    actual_seq_q: T.Tensor((BATCH,), DType.INT32),
    actual_seq_k: T.Tensor((BATCH,), DType.INT32),
    block_table: T.Tensor((BLOCK_TABLE_SIZE,), DType.INT32),
    metadata: T.Tensor((1024,), DType.INT32),
    score: T.Tensor((TQ, 1, SK), DType.FP32),
    sparse_indices: T.Tensor((TQ, 1, TOP_K), DType.INT32),
    s_deq_out: T.Tensor((TQN, SK), DType.FP16),
):
    s_deq = T.compute.gemm(query, key_access, shape=(TQN, SK), dtype=DType.FP16)
    T.copy(s_deq, s_deq_out)

    weights_scaled = T.compute.mul(weights, query_scale)

    key_scale_fp32 = T.compute.cast(key_scale_access, shape=(TQ, 1, SK), dtype=DType.FP32)
    score_scaled = T.compute.mul(score, key_scale_fp32)

    sorted_score = T.compute.topk(score_scaled, score_scaled)
    sorted_idx = T.compute.cast(sorted_score, shape=(TQ, 1, SK), dtype=DType.INT32)
    topk_idx = T.compute.view(sorted_idx, shape=(TQ, 1, TOP_K), dtype=DType.INT32)
    T.copy(topk_idx, sparse_indices)
