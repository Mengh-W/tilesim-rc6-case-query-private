# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
B, V, SURVIVORS = T.define_symbol(3)



@T.prim_func
def gelu_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    one: T.Tensor((1,), dtype_x),
    neg_alpha: T.Tensor((1,), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("gelu", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start

        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        one_tile = T.alloc.ub((1,), dtype_x)
        neg_alpha_tile = T.alloc.ub((1,), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(one[0:1], one_tile[0:1])
        T.copy(neg_alpha[0:1], neg_alpha_tile[0:1])

        x_fp32 = T.compute.cast(x_tile[0:row_count, 0:COL], dtype="float32")
        one_fp32 = T.compute.cast(one_tile[0:1], dtype="float32")
        neg_alpha_fp32 = T.compute.cast(neg_alpha_tile[0:1], dtype="float32")
        one_bc_fp32 = T.compute.broadcast(one_fp32, axis=-1, shape=(row_count, COL))
        neg_alpha_x_fp32 = T.compute.muls(x_fp32, neg_alpha_fp32)
        exp_fp32 = T.compute.exp(neg_alpha_x_fp32)
        denom_fp32 = T.compute.add(exp_fp32, one_bc_fp32)
        y_fp32 = T.compute.div(x_fp32, denom_fp32)
        y_tile = T.compute.cast(y_fp32, dtype=dtype_y)
        T.copy(y_tile, y[row_start:row_end, 0:COL])

