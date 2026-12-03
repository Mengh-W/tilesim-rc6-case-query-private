# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
B, V, SURVIVORS = T.define_symbol(3)



@T.prim_func
def softmax_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("softmax", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start

        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])

        x_fp32 = T.compute.cast(x_tile[0:row_count, 0:COL], dtype="float32")
        max_fp32 = T.compute.reduce_max(x_fp32, axis=-1, shape=(row_count, 1))
        max_bc_fp32 = T.compute.broadcast(max_fp32, axis=-1, shape=(row_count, COL))
        x_shift_fp32 = T.compute.sub(x_fp32, max_bc_fp32)
        exp_fp32 = T.compute.exp(x_shift_fp32)
        sum_fp32 = T.compute.reduce_sum(exp_fp32, axis=-1, shape=(row_count, 1))
        sum_bc_fp32 = T.compute.broadcast(sum_fp32, axis=-1, shape=(row_count, COL))
        y_fp32 = T.compute.div(exp_fp32, sum_bc_fp32)
        y_tile = T.compute.cast(y_fp32, dtype=dtype_y)
        T.copy(y_tile, y[row_start:row_end, 0:COL])

