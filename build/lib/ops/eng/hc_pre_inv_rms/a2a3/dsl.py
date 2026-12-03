# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""HcPreInvRms vector-stage DSL kernel (migrated from master vec_op).

Faithful mapping of the master ``hc_pre_inv_rms_l0``:

    x [A, HC, D] -> cast FP32 -> square -> reduce over HC -> reduce over D
    -> rms = sqrt(sum + 1) -> inv = 1 / rms   (written to [A, 1] GM)

The master's ``mul(reduce, reduce, one)`` (a source-level Muls by 1.0) is kept
as ``T.compute.muls(reduce, 1.0, ...)``; the ``one`` constant tensor is
represented by a ``[1]`` UB tile used as the dividend in the final division,
mirroring the established dev_zzh one-tensor pattern (see
ops/eng/_deepseek_v4_hot_ops/gate.py).
"""
from __future__ import annotations

from core.frontend.dsl import T


A, HC, D, UB_FACTOR_A, BLOCK_NUM_A, BLOCK_FACTOR_A, UB_LOOP = T.define_symbol(7)
dtype_x = T.define_symbol(1)[0]


@T.prim_func
def hc_pre_inv_rms_l0(
    x: T.Tensor((A, HC, D), dtype_x),
    inv_rms_out: T.Tensor((A, 1), "float32"),
):
    with T.task("hc_pre_inv_rms", grid=(BLOCK_NUM_A, UB_LOOP), core_type="AIV") as (b, u):
        block_start = b * BLOCK_FACTOR_A
        block_end = T.min((b + 1) * BLOCK_FACTOR_A, A)
        row_start = T.min(block_start + u * UB_FACTOR_A, block_end)
        row_end = T.min(row_start + UB_FACTOR_A, block_end)
        row_size = row_end - row_start

        # The last block is clipped to A, so its trailing (b, u) iterations have
        # row_size == 0; skip them (dev_zzh rejects zero-size regions).
        if row_size > 0:
            x_tile = T.alloc.ub((UB_FACTOR_A, HC, D), dtype_x)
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
            T.copy(inv, inv_rms_out[row_start:row_end, 0:1])
