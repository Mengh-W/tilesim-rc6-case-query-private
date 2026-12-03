# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

S1, S2, D1, D2, ACCESS_ROWS, LOAD_GROUPS, dtype = T.define_symbol(7)

# SparseFlashAttention 理论下界 DSL（移植自 master cv_fused_op）。
# 复用 FA 计算骨架（QK^T -> softmax -> PV），并以 sparse_cube_load 在
# AIC MTE2 上显式计稀疏 K/V 的 cube 侧 L1 搬入（access_groups 表达
# 独立稀疏访问组数）。


@T.prim_func
def sparse_flash_attention(
    q: T.Tensor((S1, D1), dtype),
    sparse_k: T.Tensor((D1, S2), dtype),
    sparse_v: T.Tensor((S2, D2), dtype),
    sparse_indices: T.Tensor((ACCESS_ROWS, S2), DType.INT32),
    out: T.Tensor((S1, D2), dtype),
):
    sparse_k_l1 = T.compute.sparse_cube_load(sparse_k, shape=(D1, S2), dtype=dtype,
                                             access_groups=LOAD_GROUPS)
    qk_l0c = T.compute.gemm(q, sparse_k_l1, shape=(S1, S2), dtype=DType.FP32)
    qk_ub = T.compute.mul(qk_l0c, qk_l0c, shape=(S1, S2), dtype=dtype)
    row_max = T.compute.reduce_max(qk_ub, axis=1, shape=(S1, 1), dtype=dtype)
    row_max_bc = T.compute.broadcast(row_max, axis=1, shape=(S1, S2), dtype=dtype)
    shifted = T.compute.sub(qk_ub, row_max_bc, dtype=dtype)
    exp_scores = T.compute.exp(shifted, dtype=dtype)
    row_sum = T.compute.reduce_sum(exp_scores, axis=1, shape=(S1, 1), dtype=dtype)
    row_sum_bc = T.compute.broadcast(row_sum, axis=1, shape=(S1, S2), dtype=dtype)
    prob = T.compute.div(exp_scores, row_sum_bc, dtype=dtype)

    sparse_v_l1 = T.compute.sparse_cube_load(sparse_v, shape=(S2, D2), dtype=dtype,
                                             access_groups=LOAD_GROUPS)
    out_l0c = T.compute.gemm(prob, sparse_v_l1, shape=(S1, D2), dtype=DType.FP32)
    T.copy(out_l0c, out)
