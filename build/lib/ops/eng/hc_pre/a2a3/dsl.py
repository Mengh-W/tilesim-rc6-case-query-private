# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""HcPre fused DSL kernel (migrated from master cv_fused_op/hc_pre.py).

Master's composite ``EngHcPre`` ran the two component operators
(EngHcPreInvRms then EngHcPreSinkhorn) back-to-back in a custom ``run()``.
dev_zzh's ``EngineeringOperator.run`` is @final and the dev_zzh engine rejects
bare cross-task GM sharing without an explicit pipe, so both stages are fused
into two AIV tasks of a single prim_func:

- ``hc_pre_y``:   weighted sum over HC of x * mixes[:, 0:HC], per D chunk
                  (master's sinkhorn "y" task; it never consumes inv_rms).
- ``hc_pre_row``: per row, stage 1 computes inv = 1/sqrt(sum(x^2)+1) into a
                  UB tile (the master's [t, 1] stage-1 output), then stage 2
                  runs the master's "pre" / "post" / "comb" math inline,
                  consuming that UB ``inv`` exactly where master's sinkhorn
                  DSL reads the [t, 1] FP32 input.

The master's mixing math (mul/add/Muls-by-1.0 chains, exp, softmax-style
row/col normalize and 19 Sinkhorn iterations) is preserved op-for-op.

Notes:
- The row-count symbol is named ``BS`` (master's composite calls it ``T``);
  the DSL namespace itself is ``T``, and a ``T`` dynamic_shape key would
  corrupt expression substitution (``T.min`` -> ``128.min``).
- ``hc_scale`` ([3]) and ``gamma`` ([MIX_HC]) are declared but never read —
  master's sinkhorn DSL never reads ``hc_scale``, and the composite's gamma
  input is not consumed by either component either (placeholder params).
- The source protocol overhead (``_source_pipeline_overhead``) is not charged
  in the dev_zzh model (see operator.py).
"""
from __future__ import annotations

from core.frontend.dsl import T


BS, HC, D, HC_ALIGN, MIX_HC, ROW_FACTOR, USED_CORE, ROW_LOOP, D_FACTOR, D_LOOP = T.define_symbol(10)
dtype_x, dtype_y = T.define_symbol(2)


@T.prim_func
def hc_pre(
    mixes: T.Tensor((BS, MIX_HC), "float32"),
    hc_scale: T.Tensor((3,), "float32"),
    hc_base: T.Tensor((MIX_HC,), "float32"),
    x: T.Tensor((BS, HC, D), dtype_x),
    gamma: T.Tensor((MIX_HC,), dtype_x),
    y_out: T.Tensor((BS, D), dtype_y),
    post_out: T.Tensor((BS, HC), "float32"),
    comb_out: T.Tensor((BS, HC, HC), "float32"),
):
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
    # row task: stage 1 (inv_rms) + stage 2 (pre / post / comb)
    # ------------------------------------------------------------------ #
    with T.task("hc_pre_row", grid=(USED_CORE, ROW_LOOP), core_type="AIV") as (c, r):
        row_start = c * ROW_LOOP * ROW_FACTOR + r * ROW_FACTOR
        row_end = T.min(row_start + ROW_FACTOR, BS)
        row_size = row_end - row_start

        # ---- stage 1: inv_rms for this row (UB tile, no GM intermediate) ----
        x_tile = T.alloc.ub((ROW_FACTOR, HC, D), dtype_x)
        T.copy(x[row_start:row_end, 0:HC, 0:D], x_tile[0:row_size, 0:HC, 0:D])

        one_ub = T.alloc.ub((1,), "float32")
        x_fp32 = T.compute.cast(x_tile[0:row_size, 0:HC, 0:D], dtype="float32")
        square = T.compute.mul(x_fp32, x_fp32, shape=(row_size, HC, D), dtype="float32")
        reduce_hc = T.compute.reduce_sum(square, axis=-1, shape=(row_size, HC), dtype="float32")
        reduce = T.compute.reduce_sum(reduce_hc, axis=-1, shape=(row_size, 1), dtype="float32")
        # master: T.TileOp.mul(reduce_valid, reduce_valid, one) -> Muls by 1.0
        reduce_mul1 = T.compute.muls(reduce, 1.0, shape=(row_size, 1), dtype="float32")
        reduce_plus1 = T.compute.add(reduce_mul1, one_ub[0:1])
        sqrt_val = T.compute.sqrt(reduce_plus1)
        inv = T.compute.div(one_ub[0:1], sqrt_val, shape=(row_size, 1), dtype="float32")

        # ---- stage 2a: pre (sigmoid-style mix pre-scaling; result is scratch) ----
        mix_tile = T.alloc.ub((ROW_FACTOR, HC), "float32")
        base_hc = T.alloc.ub((HC,), "float32")
        T.copy(mixes[row_start:row_end, 0:HC], mix_tile[0:row_size, 0:HC])
        T.copy(hc_base[0:HC], base_hc[0:HC])
        inv_bc = T.compute.broadcast(inv, axis=-1, shape=(row_size, HC), dtype="float32")
        mix1 = T.compute.mul(mix_tile[0:row_size, 0:HC], inv_bc, shape=(row_size, HC), dtype="float32")
        mix2 = T.compute.muls(mix1, 1.0, shape=(row_size, HC), dtype="float32")
        mix3 = T.compute.add(mix2, base_hc[0:HC])
        mix4 = T.compute.muls(mix3, 1.0, shape=(row_size, HC), dtype="float32")
        mix5 = T.compute.exp(mix4)
        mix6 = T.compute.add(mix5, one_ub[0:1])
        mix7 = T.compute.div(one_ub[0:1], mix6, shape=(row_size, HC), dtype="float32")
        mix8 = T.compute.add(mix7, one_ub[0:1])

        # ---- stage 2b: post (sigmoid-style post scaling -> post_out) ----
        post_tile = T.alloc.ub((ROW_FACTOR, HC), "float32")
        base_hc2 = T.alloc.ub((HC,), "float32")
        T.copy(mixes[row_start:row_end, HC:2 * HC], post_tile[0:row_size, 0:HC])
        T.copy(hc_base[HC:2 * HC], base_hc2[0:HC])
        inv_bc2 = T.compute.broadcast(inv, axis=-1, shape=(row_size, HC), dtype="float32")
        post1 = T.compute.mul(post_tile[0:row_size, 0:HC], inv_bc2, shape=(row_size, HC), dtype="float32")
        post2 = T.compute.muls(post1, 1.0, shape=(row_size, HC), dtype="float32")
        post3 = T.compute.add(post2, base_hc2[0:HC])
        post4 = T.compute.muls(post3, 1.0, shape=(row_size, HC), dtype="float32")
        post5 = T.compute.exp(post4)
        post6 = T.compute.add(post5, one_ub[0:1])
        post7 = T.compute.div(one_ub[0:1], post6, shape=(row_size, HC), dtype="float32")
        post8 = T.compute.muls(post7, 1.0, shape=(row_size, HC), dtype="float32")
        T.copy(post8, post_out[row_start:row_end, 0:HC])

        # ---- stage 2c: comb (softmax-style row/col normalize + 19 iters) ----
        comb_tile = T.alloc.ub((ROW_FACTOR, HC, HC), "float32")
        base_comb = T.alloc.ub((HC, HC), "float32")
        T.copy(mixes[row_start:row_end, 2 * HC:MIX_HC], comb_tile[0:row_size, 0:HC, 0:HC])
        T.copy(hc_base[2 * HC:MIX_HC], base_comb[0:HC, 0:HC])
        inv_comb_bc = T.compute.broadcast(inv, axis=-1, shape=(row_size, HC, HC), dtype="float32")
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
