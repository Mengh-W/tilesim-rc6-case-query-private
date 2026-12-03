# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


B, S, D, N, TM, dtype_x, dtype_y = T.define_symbol(7)


@T.prim_func
def hc_post_l0(
    branch_output: T.Tensor((B, S, D), dtype_x),
    res_unused: T.Tensor((B, S, N, D), dtype_x),
    h_post: T.Tensor((N,), "float32"),
    comb_unused: T.Tensor((B, S, N, N), "float32"),
    output: T.Tensor((B, N, S, D), dtype_y),
):
    row_tiles = T.ceildiv(S, TM)

    with T.task("hc_post_stream", grid=(B, N, row_tiles), core_type="AIV") as (b, n, i):
        weight = T.alloc.ub((1,), "float32")
        T.copy(h_post[n:n + 1], weight[0:1])

        row_start = i * TM
        row_end = T.min((i + 1) * TM, S)
        row_size = row_end - row_start

        x_tile = T.alloc.ub((TM, D), dtype_x)
        T.copy(branch_output[b, row_start:row_end, 0:D], x_tile[0:row_size, 0:D])
        x_fp32 = T.compute.cast(x_tile[0:row_size, 0:D], dtype="float32")
        y_fp32 = T.compute.muls(x_fp32, weight[0:1])
        y_tile = T.compute.cast(y_fp32, dtype=dtype_y)
        T.copy(y_tile, output[b, n, row_start:row_end, 0:D])
