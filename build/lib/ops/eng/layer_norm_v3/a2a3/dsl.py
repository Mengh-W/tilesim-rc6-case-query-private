# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def layer_norm_v3_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    beta: T.Tensor((COL,), dtype_beta),
    d_inv: T.Tensor((1,), dtype_x),
    eps: T.Tensor((1,), dtype_x),
    one: T.Tensor((1,), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
    mean_out: T.Tensor((ROW, 1), dtype_mean),
    rstd_out: T.Tensor((ROW, 1), dtype_rstd),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("layer_norm_v3", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        gamma_tile = T.alloc.ub((COL,), dtype_gamma)
        beta_tile = T.alloc.ub((COL,), dtype_beta)
        d_inv_tile = T.alloc.ub((1,), dtype_x)
        eps_tile = T.alloc.ub((1,), dtype_x)
        one_tile = T.alloc.ub((1,), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(gamma[0:COL], gamma_tile[0:COL])
        T.copy(beta[0:COL], beta_tile[0:COL])
        T.copy(d_inv[0:1], d_inv_tile[0:1])
        T.copy(eps[0:1], eps_tile[0:1])
        T.copy(one[0:1], one_tile[0:1])
        x_fp32 = T.compute.cast(x_tile[0:row_count, 0:COL], dtype="float32")
        gamma_fp32 = T.compute.cast(gamma_tile[0:COL], dtype="float32")
        beta_fp32 = T.compute.cast(beta_tile[0:COL], dtype="float32")
        d_inv_fp32 = T.compute.cast(d_inv_tile[0:1], dtype="float32")
        eps_fp32 = T.compute.cast(eps_tile[0:1], dtype="float32")
        one_fp32 = T.compute.cast(one_tile[0:1], dtype="float32")
        row_sum = T.compute.reduce_sum(x_fp32, axis=-1, shape=(row_count, 1))
        mean = T.compute.muls(row_sum, d_inv_fp32)
        mean_tile = T.compute.cast(mean, dtype=dtype_mean)
        T.copy(mean_tile, mean_out[row_start:row_end, 0:1])
        mean_bc = T.compute.broadcast(mean, axis=-1, shape=(row_count, COL))
        centered = T.compute.sub(x_fp32, mean_bc)
        sq = T.compute.mul(centered, centered)
        var_sum = T.compute.reduce_sum(sq, axis=-1, shape=(row_count, 1))
        var = T.compute.muls(var_sum, d_inv_fp32)
        var_eps = T.compute.add(var, eps_fp32)
        sqrt_v = T.compute.sqrt(var_eps)
        rstd = T.compute.div(one_fp32, sqrt_v)
        rstd_tile = T.compute.cast(rstd, dtype=dtype_rstd)
        T.copy(rstd_tile, rstd_out[row_start:row_end, 0:1])
        rstd_bc = T.compute.broadcast(rstd, axis=-1, shape=(row_count, COL))
        y_fp32 = T.compute.mul(centered, rstd_bc)
        y_gamma = T.compute.mul(y_fp32, gamma_fp32)
        y_beta = T.compute.add(y_gamma, beta_fp32)
        y_tile = T.compute.cast(y_beta, dtype=dtype_y)
        T.copy(y_tile, y[row_start:row_end, 0:COL])

