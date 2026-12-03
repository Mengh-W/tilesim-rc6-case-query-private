# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def add_rms_norm_bias_l0(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    bias: T.Tensor((COL,), dtype_x),
    d_inv: T.Tensor((1,), dtype_x),
    gamma: T.Tensor((COL,), dtype_gamma),
    y_out: T.Tensor((ROW, COL), dtype_x),
    rstd_out: T.Tensor((ROW, 1), dtype_rstd),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("add_rms_norm_bias", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x1_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        x2_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        bias_tile = T.alloc.ub((COL,), dtype_x)
        d_inv_tile = T.alloc.ub((1,), dtype_x)
        gamma_tile = T.alloc.ub((COL,), dtype_gamma)
        T.copy(x1[row_start:row_end, 0:COL], x1_tile[0:row_count, 0:COL])
        T.copy(x2[row_start:row_end, 0:COL], x2_tile[0:row_count, 0:COL])
        T.copy(bias[0:COL], bias_tile[0:COL])
        T.copy(d_inv[0:1], d_inv_tile[0:1])
        T.copy(gamma[0:COL], gamma_tile[0:COL])
        x1_fp32 = T.compute.cast(x1_tile[0:row_count, 0:COL], dtype="float32")
        x2_fp32 = T.compute.cast(x2_tile[0:row_count, 0:COL], dtype="float32")
        bias_fp32 = T.compute.cast(bias_tile[0:COL], dtype="float32")
        d_inv_fp32 = T.compute.cast(d_inv_tile[0:1], dtype="float32")
        gamma_fp32 = T.compute.cast(gamma_tile[0:COL], dtype="float32")
        added = T.compute.add(x1_fp32, x2_fp32)
        added_bias = T.compute.add(added, bias_fp32)
        sq = T.compute.mul(added_bias, added_bias)
        reduced = T.compute.reduce_sum(sq, axis=-1, shape=(row_count, 1))
        mean_sq = T.compute.muls(reduced, d_inv_fp32)
        sqrt_v = T.compute.sqrt(mean_sq)
        rstd = T.compute.div(d_inv_fp32, sqrt_v)
        rstd_tile = T.compute.cast(rstd, dtype=dtype_rstd)
        T.copy(rstd_tile, rstd_out[row_start:row_end, 0:1])
        rstd_bc = T.compute.broadcast(rstd, axis=-1, shape=(row_count, COL))
        y_fp32 = T.compute.mul(added_bias, rstd_bc)
        y_gamma = T.compute.mul(y_fp32, gamma_fp32)
        y_tile = T.compute.cast(y_gamma, dtype=dtype_x)
        T.copy(y_tile, y_out[row_start:row_end, 0:COL])

