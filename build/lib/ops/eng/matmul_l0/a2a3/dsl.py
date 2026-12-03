# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Matmul engineering DSL kernels."""
from __future__ import annotations

from core.frontend.dsl import T


from ops.eng.matmul_l0.a2a3.tiling import MatMulTilingPredictor

M, N, K, input_dtype, output_dtype, tm, tn, tk1, tk0 = T.define_symbol(9)
TRANS_A, TRANS_B, AR, AC, BR, BC, ATR, ATC, BTR, BTC = T.define_symbol(10)


@T.prim_func
def matmul_l0(
    src1: T.Tensor((AR, AC), input_dtype),
    src2: T.Tensor((BR, BC), input_dtype),
    output: T.Tensor((M, N), output_dtype),
):
    m_tiles = T.ceildiv(M, tm)
    n_tiles = T.ceildiv(N, tn)
    k_tiles = T.ceildiv(K, tk0)

    with T.task("matmul_l0", grid=(m_tiles, n_tiles), core_type="AIC") as (i, j):
        row_start = i * tm
        col_start = j * tn
        row_end = T.min(row_start + tm, M)
        col_end = T.min(col_start + tn, N)
        row_size = row_end - row_start
        col_size = col_end - col_start

        src1_l1 = T.alloc.l1((ATR, ATC), input_dtype)
        src2_l1 = T.alloc.l1((BTR, BTC), input_dtype)
        src1_l0 = T.alloc.l0a((ATR, ATC), input_dtype)
        src2_l0 = T.alloc.l0b((BTR, BTC), input_dtype)
        out_l0c = T.alloc.l0c((tm, tn), output_dtype)

        for k_idx in T.serial(k_tiles):
            k_start = k_idx * tk0
            k_end = T.min(k_start + tk0, K)
            k_size = k_end - k_start

            if TRANS_A:
                T.copy(src1[k_start:k_end, row_start:row_end], src1_l1[0:k_size, 0:row_size])
            else:
                T.copy(src1[row_start:row_end, k_start:k_end], src1_l1[0:row_size, 0:k_size])
            if TRANS_B:
                T.copy(src2[col_start:col_end, k_start:k_end], src2_l1[0:col_size, 0:k_size])
            else:
                T.copy(src2[k_start:k_end, col_start:col_end], src2_l1[0:k_size, 0:col_size])
            if TRANS_A:
                T.copy(src1_l1[0:k_size, 0:row_size], src1_l0[0:k_size, 0:row_size])
            else:
                T.copy(src1_l1[0:row_size, 0:k_size], src1_l0[0:row_size, 0:k_size])
            if TRANS_B:
                T.copy(src2_l1[0:col_size, 0:k_size], src2_l0[0:col_size, 0:k_size])
            else:
                T.copy(src2_l1[0:k_size, 0:col_size], src2_l0[0:k_size, 0:col_size])
            if TRANS_A:
                if TRANS_B:
                    T.compute.gemm(src1_l0[0:k_size, 0:row_size], src2_l0[0:col_size, 0:k_size],
                                   out_l0c[0:row_size, 0:col_size], transpose_a=True, transpose_b=True, init=(k_idx == 0))
                else:
                    T.compute.gemm(src1_l0[0:k_size, 0:row_size], src2_l0[0:k_size, 0:col_size],
                                   out_l0c[0:row_size, 0:col_size], transpose_a=True, init=(k_idx == 0))
            else:
                if TRANS_B:
                    T.compute.gemm(src1_l0[0:row_size, 0:k_size], src2_l0[0:col_size, 0:k_size],
                                   out_l0c[0:row_size, 0:col_size], transpose_b=True, init=(k_idx == 0))
                else:
                    T.compute.gemm(src1_l0[0:row_size, 0:k_size], src2_l0[0:k_size, 0:col_size],
                                   out_l0c[0:row_size, 0:col_size], init=(k_idx == 0))

        T.copy(out_l0c[0:row_size, 0:col_size], output[row_start:row_end, col_start:col_end])
