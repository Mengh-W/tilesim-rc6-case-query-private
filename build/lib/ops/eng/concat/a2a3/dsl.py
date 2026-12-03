# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def concat_l0(
    x1: T.Tensor((ROW, D1), dtype_x),
    x2: T.Tensor((ROW, D2), dtype_x),
    y: T.Tensor((ROW, D1 + D2), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("concat", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x1_tile = T.alloc.ub((lane_rows, D1), dtype_x)
        x2_tile = T.alloc.ub((lane_rows, D2), dtype_x)
        T.copy(x1[row_start:row_end, 0:D1], x1_tile[0:row_count, 0:D1])
        T.copy(x2[row_start:row_end, 0:D2], x2_tile[0:row_count, 0:D2])
        T.copy(x1_tile[0:row_count, 0:D1], y[row_start:row_end, 0:D1])
        T.copy(x2_tile[0:row_count, 0:D2], y[row_start:row_end, D1:D1 + D2])

