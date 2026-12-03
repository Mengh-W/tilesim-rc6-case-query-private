# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.frontend.dsl import T


B, D_in, D_out, L, kernel_size, input_dtype, output_dtype, tb, tl = T.define_symbol(9)



@T.prim_func
def causal_conv1d_l0(
    x: T.Tensor((B, D_in, L), input_dtype),
    weight: T.Tensor((D_out, D_in, kernel_size), input_dtype),
    output: T.Tensor((B, D_out, L), output_dtype),
):
    with T.task("causal_conv1d_mmad", grid=(T.ceildiv(B, tb), T.ceildiv(L, tl)), core_type="AIC") as (b_idx, l_idx):
        b_start = b_idx * tb
        b_end = T.min(b_start + tb, B)
        b_len = b_end - b_start
        l_start = l_idx * tl
        l_end = T.min(l_start + tl, L)
        l_len = l_end - l_start
        causal_window = T.min(kernel_size, l_end)
        x_load_start = l_end - causal_window
        k_l1 = D_in * kernel_size

        weight_l1 = T.alloc.l1((D_out, D_in, kernel_size), input_dtype)
        x_l1 = T.alloc.l1((b_len, D_in, kernel_size), input_dtype)
        x_l0a = T.alloc.l0a((b_len, k_l1), input_dtype)
        w_l0b = T.alloc.l0b((k_l1, D_out), input_dtype)
        out_l0c = T.alloc.l0c((b_len, D_out), output_dtype)

        T.copy(weight[0:D_out, 0:D_in, 0:kernel_size], weight_l1[0:D_out, 0:D_in, 0:kernel_size])
        T.copy(x[b_start:b_end, 0:D_in, x_load_start:l_end], x_l1[0:b_len, 0:D_in, 0:causal_window])
        T.copy(x_l1[0:b_len, 0:D_in, 0:kernel_size], x_l0a[0:b_len, 0:k_l1])
        T.copy(weight_l1[0:D_out, 0:D_in, 0:kernel_size], w_l0b[0:k_l1, 0:D_out])
        T.compute.gemm(x_l0a[0:b_len, 0:k_l1], w_l0b[0:k_l1, 0:D_out], out_l0c[0:b_len, 0:D_out], init=True)
        T.copy(out_l0c[0:b_len, 0:D_out], output[b_start:b_end, 0:D_out, l_start:l_end])

