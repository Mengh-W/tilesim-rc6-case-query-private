# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

(
    FIA_ROWS,
    FIA_SCORE_COLS,
    FIA_D_QK,
    FIA_D2,
    FIA_LOAD_GROUPS,
    FIA_INPUT_DTYPE,
    FIA_OUTPUT_DTYPE,
    FIA_HAS_MASK,
    FIA_HAS_PAGE,
) = T.define_symbol(9)

# FusedInferAttentionScore 理论下界 DSL（移植自 master cv_fused_op）。
# 数学骨架同 FA（QK^T -> softmax -> PV），FIA_HAS_PAGE 时 K/V 经
# sparse_cube_load 在 AIC MTE2 上计 paged cache 的 L1 搬入；
# FIA_HAS_MASK 时按 attention mask 做逐元素 select。


@T.prim_func
def fused_infer_attention(
    q: T.Tensor((FIA_ROWS, FIA_D_QK), FIA_INPUT_DTYPE),
    k: T.Tensor((FIA_D_QK, FIA_SCORE_COLS), FIA_INPUT_DTYPE),
    v: T.Tensor((FIA_SCORE_COLS, FIA_D2), FIA_INPUT_DTYPE),
    mask: T.Tensor((FIA_ROWS, FIA_SCORE_COLS), DType.BOOL),
    out: T.Tensor((FIA_ROWS, FIA_D2), FIA_OUTPUT_DTYPE),
):
    if FIA_HAS_PAGE:
        k_l1 = T.compute.sparse_cube_load(k, shape=(FIA_D_QK, FIA_SCORE_COLS),
                                          dtype=FIA_INPUT_DTYPE,
                                          access_groups=FIA_LOAD_GROUPS)
        scores_l0c = T.compute.gemm(q, k_l1, shape=(FIA_ROWS, FIA_SCORE_COLS),
                                    dtype=DType.FP32)
    else:
        scores_l0c = T.compute.gemm(q, k, shape=(FIA_ROWS, FIA_SCORE_COLS),
                                    dtype=DType.FP32)
    scores_ub = T.compute.muls(scores_l0c, scale_value, shape=(FIA_ROWS, FIA_SCORE_COLS),
                               dtype=FIA_INPUT_DTYPE)
    if FIA_HAS_MASK:
        scores_ub = T.compute.select(mask, scores_ub, shape=(FIA_ROWS, FIA_SCORE_COLS),
                                     dtype=FIA_INPUT_DTYPE)

    row_max = T.compute.reduce_max(scores_ub, axis=1, shape=(FIA_ROWS, 1), dtype=FIA_INPUT_DTYPE)
    row_max_bc = T.compute.broadcast(row_max, axis=1, shape=(FIA_ROWS, FIA_SCORE_COLS),
                                     dtype=FIA_INPUT_DTYPE)
    shifted = T.compute.sub(scores_ub, row_max_bc, dtype=FIA_INPUT_DTYPE)
    exp_scores = T.compute.exp(shifted, dtype=FIA_INPUT_DTYPE)
    row_sum = T.compute.reduce_sum(exp_scores, axis=1, shape=(FIA_ROWS, 1), dtype=FIA_INPUT_DTYPE)
    row_sum_bc = T.compute.broadcast(row_sum, axis=1, shape=(FIA_ROWS, FIA_SCORE_COLS),
                                     dtype=FIA_INPUT_DTYPE)
    prob = T.compute.div(exp_scores, row_sum_bc, dtype=FIA_INPUT_DTYPE)

    if FIA_HAS_PAGE:
        v_l1 = T.compute.sparse_cube_load(v, shape=(FIA_SCORE_COLS, FIA_D2),
                                          dtype=FIA_INPUT_DTYPE,
                                          access_groups=FIA_LOAD_GROUPS)
        out_l0c = T.compute.gemm(prob, v_l1, shape=(FIA_ROWS, FIA_D2), dtype=DType.FP32)
    else:
        out_l0c = T.compute.gemm(prob, v, shape=(FIA_ROWS, FIA_D2), dtype=DType.FP32)
    out_ub = T.compute.cast(out_l0c, shape=(FIA_ROWS, FIA_D2), dtype=FIA_OUTPUT_DTYPE)
    T.copy(out_ub, out)
