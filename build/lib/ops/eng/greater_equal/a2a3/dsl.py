# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
B, V, SURVIVORS = T.define_symbol(3)



@T.prim_func
def greater_equal_l0(
    x1: T.Tensor((ROW, COL), dtype_x),
    x2: T.Tensor((ROW, COL), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("greater_equal", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        x1_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        x2_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        T.copy(
            x1[row_start:row_end, 0:COL],
            x1_tile[0:row_end - row_start, 0:COL],
        )
        T.copy(
            x2[row_start:row_end, 0:COL],
            x2_tile[0:row_end - row_start, 0:COL],
        )
        y_tile = T.compute.greater_equal(
            x1_tile[0:row_end - row_start, 0:COL],
            x2_tile[0:row_end - row_start, 0:COL],
        )
        T.copy(y_tile, y[row_start:row_end, 0:COL])

