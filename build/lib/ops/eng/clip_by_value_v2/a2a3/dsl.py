# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def clip_by_value_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    min_val: T.Tensor((ROW, COL), dtype_x),
    max_val: T.Tensor((ROW, COL), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("clip_by_value", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        min_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        max_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(min_val[row_start:row_end, 0:COL], min_tile[0:row_count, 0:COL])
        T.copy(max_val[row_start:row_end, 0:COL], max_tile[0:row_count, 0:COL])
        clipped = T.compute.max(x_tile[0:row_count, 0:COL], min_tile[0:row_count, 0:COL])
        out_tile = T.compute.min(clipped, max_tile[0:row_count, 0:COL])
        T.copy(out_tile, y[row_start:row_end, 0:COL])

