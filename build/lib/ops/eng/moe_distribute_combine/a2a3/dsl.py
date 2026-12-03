# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def moe_distribute_combine_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    scale: T.Tensor((1,), dtype_x),
    bias: T.Tensor((ROW, COL), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("moe_distribute_combine", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        bias_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        scale_tile = T.alloc.ub((1,), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(bias[row_start:row_end, 0:COL], bias_tile[0:row_count, 0:COL])
        T.copy(scale[0:1], scale_tile[0:1])
        scaled = T.compute.mul(x_tile[0:row_count, 0:COL], scale_tile[0:1])
        summed = T.compute.add(scaled, bias_tile[0:row_count, 0:COL])
        out_tile = T.compute.cast(summed, dtype=dtype_y)
        T.copy(out_tile, y[row_start:row_end, 0:COL])

