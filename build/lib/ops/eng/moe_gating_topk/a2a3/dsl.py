# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
HAS_BIAS, dtype_bias = T.define_symbol(2)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def moe_gating_topk_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    bias: T.Tensor((COL,), dtype_bias),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("moe_gating_topk", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        one_tile = T.alloc.ub((lane_rows, COL), dtype_y)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        neg_x = T.compute.sub(one_tile[0:row_count, 0:COL], x_tile[0:row_count, 0:COL])
        exp_neg = T.compute.exp(neg_x)
        denom = T.compute.add(exp_neg, one_tile[0:row_count, 0:COL])
        prob = T.compute.div(one_tile[0:row_count, 0:COL], denom)
        if HAS_BIAS:
            # aclnnMoeGatingTopK: bias affects expert selection after normalization.
            bias_tile = T.alloc.ub((COL,), dtype_bias)
            T.copy(bias[0:COL], bias_tile[0:COL])
            bias_cast = T.compute.cast(bias_tile[0:COL], dtype="float32")
            bias_rows = T.compute.broadcast(bias_cast, axis=0, shape=(row_count, COL))
            prob_fp32 = T.compute.cast(prob, dtype="float32")
            scores = T.compute.add(prob_fp32, bias_rows)
            # Existing TOPK is a performance placeholder, not a numerical implementation.
            selected_scores = T.compute.topk(scores, scores)
            topk = T.compute.cast(selected_scores, dtype=dtype_y)
        else:
            topk = T.compute.topk(prob, prob)
        T.copy(topk, y[row_start:row_end, 0:COL])

