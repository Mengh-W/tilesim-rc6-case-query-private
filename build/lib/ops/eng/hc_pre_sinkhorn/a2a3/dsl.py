# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""HcPreSinkhorn vector-stage DSL kernel (migrated from master vec_op).

Faithful mapping of the master ``hc_pre_sinkhorn_l0`` four tasks:

- pre:   mixes[:, 0:HC] * inv_rms -> Muls 1.0 -> + hc_base[0:HC] -> Muls 1.0
         -> exp -> +1 -> 1/x -> +1        (result consumed off-chip, not modeled)
- y:     sum_hc(x[d-chunk] * mixes[:, 0:HC]) -> cast -> y_out[.., d-chunk]
- post:  mixes[:, HC:2HC] * inv_rms -> Muls 1.0 -> + hc_base[HC:2HC] -> Muls 1.0
         -> exp -> +1 -> 1/x -> Muls 1.0  -> post_out
- comb:  mixes[:, 2HC:HC_MIX] * inv_rms -> Muls 1.0 -> + hc_base[2HC:HC_MIX]
         -> softmax-ish row/col normalize, then 19 Sinkhorn iterations
         -> comb_out

Master used a single representative row in the DSL (USED_CORE=1, ROW_LOOP=1,
D_FACTOR=D) and scaled the result in ``run()`` by row-of-blocks x d-loop counts.
dev_zzh's ``EngineeringOperator.run`` is @final, so this DSL enumerates every
row / D-chunk subtask directly and lets the scheduler compute the cross-core
makespan (the per-core row span naturally matches master's ``row_of_former_block``
scale). The source-level PIPE_V interval compensation is not modeled.

``hc_scale`` ([3]) is declared but never read — master's DSL also leaves it
unused (placeholder for the source kernel's scale vector).
"""
from __future__ import annotations

from core.frontend.dsl import T


BS, HC, HC_ALIGN, HC_MIX, D, ROW_FACTOR, USED_CORE, ROW_LOOP, D_FACTOR, D_LOOP = T.define_symbol(10)
dtype_x, dtype_y = T.define_symbol(2)


@T.prim_func
def hc_pre_sinkhorn_l0(
    mixes: T.Tensor((BS, HC_MIX), "float32"),
    inv_rms: T.Tensor((BS, 1), "float32"),
    hc_scale: T.Tensor((3,), "float32"),
    hc_base: T.Tensor((HC_MIX,), "float32"),
    x: T.Tensor((BS, HC, D), dtype_x),
    y_out: T.Tensor((BS, D), dtype_y),
    post_out: T.Tensor((BS, HC), "float32"),
    comb_out: T.Tensor((BS, HC, HC), "float32"),
):
    # ------------------------------------------------------------------ #
    # pre: sigmoid-style mix pre-scaling (result is scratch, not stored)
    # ------------------------------------------------------------------ #
    with T.task("hc_pre_sinkhorn_pre", grid=(USED_CORE, ROW_LOOP), core_type="AIV") as (c, r):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        mix_tile = T.alloc.ub((ROW_FACTOR, HC), "float32")
        inv_tile = T.alloc.ub((ROW_FACTOR, 1), "float32")
        base_hc = T.alloc.ub((HC,), "float32")
        one_ub = T.alloc.ub((1,), "float32")

        T.copy(mixes[row_start:row_end, 0:HC], mix_tile[0:row_size, 0:HC])
        T.copy(inv_rms[row_start:row_end, 0:1], inv_tile[0:row_size, 0:1])
        T.copy(hc_base[0:HC], base_hc[0:HC])
        inv_bc = T.compute.broadcast(inv_tile[0:row_size, 0:1], axis=-1, shape=(row_size, HC), dtype="float32")
        mix1 = T.compute.mul(mix_tile[0:row_size, 0:HC], inv_bc, shape=(row_size, HC), dtype="float32")
        mix2 = T.compute.muls(mix1, 1.0, shape=(row_size, HC), dtype="float32")
        mix3 = T.compute.add(mix2, base_hc[0:HC])
        mix4 = T.compute.muls(mix3, 1.0, shape=(row_size, HC), dtype="float32")
        mix5 = T.compute.exp(mix4)
        mix6 = T.compute.add(mix5, one_ub[0:1])
        mix7 = T.compute.div(one_ub[0:1], mix6, shape=(row_size, HC), dtype="float32")
        mix8 = T.compute.add(mix7, one_ub[0:1])

    # ------------------------------------------------------------------ #
    # y: weighted sum over HC of x * mixes[:, 0:HC], per D chunk
    # ------------------------------------------------------------------ #
    with T.task("hc_pre_sinkhorn_y", grid=(USED_CORE, ROW_LOOP, D_LOOP), core_type="AIV") as (c, r, d_i):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start
        d_start = d_i * D_FACTOR
        d_end = T.min(d_start + D_FACTOR, D)
        d_size = d_end - d_start

        pre_tile = T.alloc.ub((ROW_FACTOR, HC), "float32")
        x_tile = T.alloc.ub((ROW_FACTOR, HC, D_FACTOR), dtype_x)
        T.copy(mixes[row_start:row_end, 0:HC], pre_tile[0:row_size, 0:HC])
        T.copy(x[row_start:row_end, 0:HC, d_start:d_end], x_tile[0:row_size, 0:HC, 0:d_size])

        x_fp32 = T.compute.cast(x_tile[0:row_size, 0:HC, 0:d_size], dtype="float32")
        pre_bc = T.compute.broadcast(pre_tile[0:row_size, 0:HC], axis=-1, shape=(row_size, HC, d_size), dtype="float32")
        weighted = T.compute.mul(x_fp32, pre_bc, shape=(row_size, HC, d_size), dtype="float32")
        y_fp32 = T.compute.reduce_sum(weighted, axis=1, shape=(row_size, d_size), dtype="float32")
        y_tile = T.compute.cast(y_fp32, dtype=dtype_y)
        T.copy(y_tile, y_out[row_start:row_end, d_start:d_end])

    # ------------------------------------------------------------------ #
    # post: sigmoid-style post scaling -> post_out
    # ------------------------------------------------------------------ #
    with T.task("hc_pre_sinkhorn_post", grid=(USED_CORE, ROW_LOOP), core_type="AIV") as (c, r):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        post_tile = T.alloc.ub((ROW_FACTOR, HC), "float32")
        inv_tile = T.alloc.ub((ROW_FACTOR, 1), "float32")
        base_hc = T.alloc.ub((HC,), "float32")
        one_ub = T.alloc.ub((1,), "float32")

        T.copy(mixes[row_start:row_end, HC:2 * HC], post_tile[0:row_size, 0:HC])
        T.copy(inv_rms[row_start:row_end, 0:1], inv_tile[0:row_size, 0:1])
        T.copy(hc_base[HC:2 * HC], base_hc[0:HC])
        inv_bc = T.compute.broadcast(inv_tile[0:row_size, 0:1], axis=-1, shape=(row_size, HC), dtype="float32")
        post1 = T.compute.mul(post_tile[0:row_size, 0:HC], inv_bc, shape=(row_size, HC), dtype="float32")
        post2 = T.compute.muls(post1, 1.0, shape=(row_size, HC), dtype="float32")
        post3 = T.compute.add(post2, base_hc[0:HC])
        post4 = T.compute.muls(post3, 1.0, shape=(row_size, HC), dtype="float32")
        post5 = T.compute.exp(post4)
        post6 = T.compute.add(post5, one_ub[0:1])
        post7 = T.compute.div(one_ub[0:1], post6, shape=(row_size, HC), dtype="float32")
        post8 = T.compute.muls(post7, 1.0, shape=(row_size, HC), dtype="float32")
        T.copy(post8, post_out[row_start:row_end, 0:HC])

    # ------------------------------------------------------------------ #
    # comb: softmax-style row/col normalize + 19 Sinkhorn iterations
    # ------------------------------------------------------------------ #
    with T.task("hc_pre_sinkhorn_comb", grid=(USED_CORE, ROW_LOOP), core_type="AIV") as (c, r):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        comb_tile = T.alloc.ub((ROW_FACTOR, HC, HC), "float32")
        inv_tile = T.alloc.ub((ROW_FACTOR, 1), "float32")
        base_comb = T.alloc.ub((HC, HC), "float32")
        one_ub = T.alloc.ub((1,), "float32")

        T.copy(mixes[row_start:row_end, 2 * HC:HC_MIX], comb_tile[0:row_size, 0:HC, 0:HC])
        T.copy(inv_rms[row_start:row_end, 0:1], inv_tile[0:row_size, 0:1])
        T.copy(hc_base[2 * HC:HC_MIX], base_comb[0:HC, 0:HC])
        inv_comb_bc = T.compute.broadcast(inv_tile[0:row_size, 0:1], axis=-1, shape=(row_size, HC, HC), dtype="float32")
        comb1 = T.compute.mul(comb_tile[0:row_size, 0:HC, 0:HC], inv_comb_bc, shape=(row_size, HC, HC), dtype="float32")
        comb2 = T.compute.muls(comb1, 1.0, shape=(row_size, HC, HC), dtype="float32")
        comb3 = T.compute.add(comb2, base_comb[0:HC, 0:HC])

        # initial row/col normalize (softmax over each row, then each column)
        row_max = T.compute.reduce_max(comb3, axis=-1, shape=(row_size, HC, 1), dtype="float32")
        row_max_bc = T.compute.broadcast(row_max, axis=-1, shape=(row_size, HC, HC), dtype="float32")
        comb4 = T.compute.sub(comb3, row_max_bc)
        comb5 = T.compute.exp(comb4)
        row_sum = T.compute.reduce_sum(comb5, axis=-1, shape=(row_size, HC, 1), dtype="float32")
        row_sum1 = T.compute.add(row_sum, one_ub[0:1])
        row_sum1_bc = T.compute.broadcast(row_sum1, axis=-1, shape=(row_size, HC, HC), dtype="float32")
        comb6 = T.compute.div(comb5, row_sum1_bc)
        comb7 = T.compute.add(comb6, one_ub[0:1])
        col_sum = T.compute.reduce_sum(comb7, axis=1, shape=(row_size, 1, HC), dtype="float32")
        col_sum1 = T.compute.add(col_sum, one_ub[0:1])
        col_sum1_bc = T.compute.broadcast(col_sum1, axis=1, shape=(row_size, HC, HC), dtype="float32")
        comb8 = T.compute.div(comb7, col_sum1_bc)

        # 19 Sinkhorn row/col normalize iterations
        for _ in T.serial(19):
            row_sum = T.compute.reduce_sum(comb8, axis=-1, shape=(row_size, HC, 1), dtype="float32")
            row_sum1 = T.compute.add(row_sum, one_ub[0:1])
            row_sum1_bc = T.compute.broadcast(row_sum1, axis=-1, shape=(row_size, HC, HC), dtype="float32")
            comb8 = T.compute.div(comb8, row_sum1_bc)
            col_sum = T.compute.reduce_sum(comb8, axis=1, shape=(row_size, 1, HC), dtype="float32")
            col_sum1 = T.compute.add(col_sum, one_ub[0:1])
            col_sum1_bc = T.compute.broadcast(col_sum1, axis=1, shape=(row_size, HC, HC), dtype="float32")
            comb8 = T.compute.div(comb8, col_sum1_bc)

        T.copy(comb8, comb_out[row_start:row_end, 0:HC, 0:HC])
