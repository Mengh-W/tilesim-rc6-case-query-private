# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def ascend_quant_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    scale: T.Tensor((COL,), dtype_x),
    offset: T.Tensor((COL,), dtype_x),
    y: T.Tensor((ROW, COL), dtype_y),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("ascend_quant", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        scale_tile = T.alloc.ub((COL,), dtype_x)
        offset_tile = T.alloc.ub((COL,), dtype_x)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(scale[0:COL], scale_tile[0:COL])
        x_fp32 = T.compute.cast(x_tile[0:row_count, 0:COL], dtype="float32")
        scale_fp32 = T.compute.cast(scale_tile[0:COL], dtype="float32")
        scaled = T.compute.mul(x_fp32, scale_fp32)
        if SQRT_MODE:
            scaled = T.compute.mul(scaled, scale_fp32)
        if HAS_OFFSET:
            T.copy(offset[0:COL], offset_tile[0:COL])
            offset_fp32 = T.compute.cast(offset_tile[0:COL], dtype="float32")
            scaled = T.compute.add(scaled, offset_fp32)
        int32_tile = T.compute.cast(scaled, dtype="int32")
        fp16_tile = T.compute.cast(int32_tile, dtype="float16")
        y_tile = T.compute.cast(fp16_tile, dtype=dtype_y)
        T.copy(y_tile, y[row_start:row_end, 0:COL])

