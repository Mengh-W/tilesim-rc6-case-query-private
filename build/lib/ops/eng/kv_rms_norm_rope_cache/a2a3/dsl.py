# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def kv_rms_norm_rope_cache_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    d_inv: T.Tensor((1,), dtype_x),
    gamma: T.Tensor((COL,), dtype_x),
    cos_table: T.Tensor((MAX_POS, COL), dtype_x),
    sin_table: T.Tensor((MAX_POS, COL), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("kv_rms_norm_rope_cache", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        d_inv_tile = T.alloc.ub((1,), dtype_x)
        gamma_tile = T.alloc.ub((COL,), dtype_x)
        cos_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        sin_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(d_inv[0:1], d_inv_tile[0:1])
        T.copy(gamma[0:COL], gamma_tile[0:COL])
        sq = T.compute.mul(x_tile[0:row_count, 0:COL], x_tile[0:row_count, 0:COL])
        summed = T.compute.reduce_sum(sq, axis=-1, shape=(row_count, 1))
        mean_sq = T.compute.muls(summed, d_inv_tile[0:1])
        sqrt_v = T.compute.sqrt(mean_sq)
        normed = T.compute.div(x_tile[0:row_count, 0:COL], sqrt_v)
        norm_gamma = T.compute.mul(normed, gamma_tile[0:COL])
        T.copy(cos_table[row_start:row_end, 0:COL], cos_tile[0:row_count, 0:COL])
        T.copy(sin_table[row_start:row_end, 0:COL], sin_tile[0:row_count, 0:COL])
        cos_part = T.compute.mul(norm_gamma, cos_tile[0:row_count, 0:COL])
        sin_part = T.compute.mul(norm_gamma, sin_tile[0:row_count, 0:COL])
        y_tile = T.compute.add(cos_part, sin_part)
        y_cast = T.compute.cast(y_tile, dtype=dtype_y)
        T.copy(y_cast, y[row_start:row_end, 0:COL])

