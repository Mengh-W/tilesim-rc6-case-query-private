# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek V4 hc_pre linear task DSL kernel.

This is a single-kernel PyPTO alignment model for the hc_pre_linear task:

    x_fp32[16, HC_DIM] x hc_fn^T[HC_DIM, 24] -> mixes_raw[16, 32]

It intentionally models only one logical block, matching the CAModel collection
case used for instruction-level accuracy checks.

[近似模型]: TileSim does not model atomic add for this task yet, so each split
writes its partial result directly to GM.
"""
from __future__ import annotations

from core.frontend.dsl import T


LINEAR_T_TILE, LINEAR_OK, LINEAR_K_PER_SPLIT, LINEAR_K_CHUNK, MIX_PAD, MIX_HC, HC_DIM, DTYPE_HCFN, \
    LINEAR_TASK_ID = T.define_symbol(9)


@T.prim_func
def hc_pre_linear(
    x_fp32: T.Tensor((LINEAR_T_TILE, HC_DIM), "float32"),
    hc_fn: T.Tensor((MIX_HC, HC_DIM), DTYPE_HCFN),
    mixes_raw: T.Tensor((LINEAR_T_TILE, MIX_PAD), "float32"),
):
    with T.task("hc_pre_linear", grid=(1,), core_type="AIC") as (_logical_idx,):
        t0 = (LINEAR_TASK_ID // LINEAR_OK) * LINEAR_T_TILE
        t1 = t0 + LINEAR_T_TILE
        k_base = (LINEAR_TASK_ID % LINEAR_OK) * LINEAR_K_PER_SPLIT

        x_l1 = T.alloc.l1((LINEAR_T_TILE, LINEAR_K_CHUNK), "float32")
        w_l1 = T.alloc.l1((MIX_PAD, LINEAR_K_CHUNK), DTYPE_HCFN)
        x_l0a = T.alloc.l0a((LINEAR_T_TILE, LINEAR_K_CHUNK), "float32")
        w_l0b = T.alloc.l0b((MIX_PAD, LINEAR_K_CHUNK), DTYPE_HCFN)
        acc_l0c = T.alloc.l0c((LINEAR_T_TILE, MIX_PAD), "float32")

        k_chunks = T.ceildiv(LINEAR_K_PER_SPLIT, LINEAR_K_CHUNK)
        for kb in T.serial(k_chunks):
            k_start = k_base + kb * LINEAR_K_CHUNK
            k_end = k_start + LINEAR_K_CHUNK

            T.copy(x_fp32[t0:t1, k_start:k_end], x_l1[0:LINEAR_T_TILE, 0:LINEAR_K_CHUNK])
            T.copy(
                hc_fn[0:MIX_HC, k_start:k_end],
                w_l1[0:MIX_PAD, 0:LINEAR_K_CHUNK],
                valid_shape=(MIX_HC, LINEAR_K_CHUNK),
            )

            T.copy(x_l1[0:LINEAR_T_TILE, 0:LINEAR_K_CHUNK], x_l0a[0:LINEAR_T_TILE, 0:LINEAR_K_CHUNK])
            T.copy(w_l1[0:MIX_PAD, 0:LINEAR_K_CHUNK], w_l0b[0:MIX_PAD, 0:LINEAR_K_CHUNK])
            T.compute.gemm(
                x_l0a[0:LINEAR_T_TILE, 0:LINEAR_K_CHUNK],
                w_l0b[0:MIX_PAD, 0:LINEAR_K_CHUNK],
                acc_l0c[0:LINEAR_T_TILE, 0:MIX_PAD],
                transpose_b=True,
                init=(kb == 0),
            )

        T.copy(acc_l0c[0:LINEAR_T_TILE, 0:MIX_PAD], mixes_raw[t0:t1, 0:MIX_PAD])
