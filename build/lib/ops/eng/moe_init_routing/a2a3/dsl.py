# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


ROW, COL, TM, dtype_x, dtype_y = T.define_symbol(5)
D1, D2 = T.define_symbol(2)
MAX_POS, NUM_EXPERTS = T.define_symbol(2)
dtype_gamma, dtype_beta, dtype_mean, dtype_rstd, dtype_idx, dtype_rowidx = T.define_symbol(6)
HAS_OFFSET, SQRT_MODE = T.define_symbol(2)



@T.prim_func
def moe_init_routing_l0(
    x: T.Tensor((ROW, COL), dtype_x),
    expertIdx: T.Tensor((ROW,), dtype_idx),
    expandedXOut: T.Tensor((ROW, COL), dtype_y),
    expandedRowIdxOut: T.Tensor((ROW,), dtype_rowidx),
    expertTokensCountOrCumsumOut: T.Tensor((NUM_EXPERTS,), dtype_idx),
    expertTokensBeforeCapacityOut: T.Tensor((NUM_EXPERTS,), dtype_idx),
):
    lane_rows = T.ceildiv(TM, 2)
    with T.task("moe_init_routing_expand", grid=(T.ceildiv(ROW, lane_rows),), core_type="AIV") as chunk:
        row_start = chunk * lane_rows
        row_end = T.min(row_start + lane_rows, ROW)
        row_count = row_end - row_start
        x_tile = T.alloc.ub((lane_rows, COL), dtype_x)
        idx_tile = T.alloc.ub((lane_rows,), dtype_idx)
        T.copy(x[row_start:row_end, 0:COL], x_tile[0:row_count, 0:COL])
        T.copy(x_tile[0:row_count, 0:COL], expandedXOut[row_start:row_end, 0:COL])
        T.copy(expertIdx[row_start:row_end], idx_tile[0:row_count])
        T.copy(idx_tile[0:row_count], expandedRowIdxOut[row_start:row_end])

    with T.task("moe_init_routing_count", grid=(NUM_EXPERTS,), core_type="AIV") as expert:
        idx_all = T.alloc.ub((ROW,), dtype_idx)
        expert_id = T.alloc.ub((1,), dtype_idx)
        T.copy(expertIdx[0:ROW], idx_all[0:ROW])
        T.copy(expertIdx[expert:expert + 1], expert_id[0:1])
        matched = T.compute.equal(idx_all[0:ROW], expert_id[0:1])
        count = T.compute.reduce_sum(matched, axis=0, shape=(1,))
        T.copy(count, expertTokensCountOrCumsumOut[expert:expert + 1])
        T.copy(count, expertTokensBeforeCapacityOut[expert:expert + 1])

