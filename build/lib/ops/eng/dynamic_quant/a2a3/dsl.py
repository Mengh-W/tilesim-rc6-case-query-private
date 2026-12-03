# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def dynamic_quant_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    scale: T.Tensor((ROW, 1), dtype_y),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("dynamic_quant", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        x_abs = T.compute.abs(x_tile[0:row_count, 0:COL])
        row_max = T.compute.reduce_max(x_abs, axis=-1, shape=(row_count, 1))
        row_max_bc = T.compute.broadcast(row_max, axis=-1, shape=(row_count, COL))
        y_tile = T.compute.div(x_tile[0:row_count, 0:COL], row_max_bc)
        y_cast = T.compute.cast(y_tile, dtype=dtype_y)
        scale_cast = T.compute.cast(row_max, dtype=dtype_y)
        T.copy(y_cast, y[row_start:row_end, 0:COL])
        T.copy(scale_cast, scale[row_start:row_end, 0:1])

