# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

TOK, HC, D, MIX_HC, HC_D, HC_HC, dtype = T.define_symbol(7)

@T.prim_func
def mhc_pre_sinkhorn(mm_res: T.Tensor((TOK, MIX_HC), DType.FP32),
                        inv_rms: T.Tensor((TOK, 1), DType.FP32),
                        hc_scale_: T.Tensor((3,), DType.FP32),
                        hc_base_: T.Tensor((MIX_HC,), DType.FP32),
                        x: T.Tensor((TOK, HC, D), dtype),
                        y_out: T.Tensor((TOK, D), dtype),
                        post_out: T.Tensor((TOK, HC), DType.FP32),
                        comb_out: T.Tensor((TOK, HC, HC), DType.FP32)):
    x_2d = T.compute.view(x, shape=(TOK, HC_D), dtype=dtype)
    x_fp32 = T.compute.cast(x_2d, shape=(TOK, HC_D), dtype=DType.FP32)
    hc_base_ub = T.compute.view(hc_base_, shape=(MIX_HC,), dtype=DType.FP32)
    hc_scale_hc = T.compute.broadcast(hc_scale_, axis=0, shape=(3, HC), dtype=DType.FP32)
    rms_res = T.compute.mul(mm_res, inv_rms, shape=(TOK, MIX_HC), dtype=DType.FP32)

    rms_res_slice_0 = T.compute.view(rms_res, offsets=(0, 0), shape=(TOK, HC), dtype=DType.FP32)
    rms_res_slice_1 = T.compute.view(rms_res, offsets=(0, HC), shape=(TOK, HC), dtype=DType.FP32)
    rms_res_slice_2 = T.compute.view(rms_res, offsets=(0, 2 * HC), shape=(TOK, HC_HC), dtype=DType.FP32)
    hc_scale_hc_slice_0 = T.compute.view(hc_scale_hc, offsets=(0, 0), shape=(1, HC), dtype=DType.FP32)
    hc_scale_hc_slice_1 = T.compute.view(hc_scale_hc, offsets=(1, 0), shape=(1, HC), dtype=DType.FP32)
    hc_scale_hc_slice_2 = T.compute.view(hc_scale_hc, offsets=(2, 0), shape=(1, HC), dtype=DType.FP32)
    hc_base_slice_0 = T.compute.view(hc_base_ub, offsets=(0,), shape=(1, HC), dtype=DType.FP32)
    hc_base_slice_1 = T.compute.view(hc_base_ub, offsets=(HC,), shape=(1, HC), dtype=DType.FP32)
    hc_base_slice_2 = T.compute.view(hc_base_ub, offsets=(2 * HC,), shape=(TOK, HC_HC), dtype=DType.FP32)

    pre = T.compute.mul(rms_res_slice_0, hc_scale_hc_slice_0, shape=(TOK, HC), dtype=DType.FP32)
    pre = T.compute.add(pre, hc_base_slice_0, shape=(TOK, HC), dtype=DType.FP32)
    pre = T.compute.muls(pre, pre, shape=(TOK, HC), dtype=DType.FP32)
    pre = T.compute.exp(pre, shape=(TOK, HC), dtype=DType.FP32)
    pre = T.compute.div(pre, pre, shape=(TOK, HC), dtype=DType.FP32)
    pre = T.compute.add(pre, pre, shape=(TOK, HC), dtype=DType.FP32)
    pre_3d = T.compute.broadcast(pre, axis=1, shape=(TOK, HC_D), dtype=DType.FP32)
    x_fp32 = T.compute.mul(pre_3d, x_fp32, shape=(TOK, HC_D), dtype=DType.FP32)
    x_reduce = T.compute.reduce_sum(x_fp32, axis=-2, shape=(TOK, D), dtype=DType.FP32)
    x_reduce_out = T.compute.cast(x_reduce, shape=(TOK, D), dtype=dtype)
    T.copy(x_reduce_out, y_out)

    post = T.compute.mul(rms_res_slice_1, hc_scale_hc_slice_1, shape=(TOK, HC), dtype=DType.FP32)
    post = T.compute.add(post, hc_base_slice_1, shape=(TOK, HC), dtype=DType.FP32)
    post = T.compute.muls(post, post, shape=(TOK, HC), dtype=DType.FP32)
    post = T.compute.exp(post, shape=(TOK, HC), dtype=DType.FP32)
    post = T.compute.div(post, post, shape=(TOK, HC), dtype=DType.FP32)
    post = T.compute.muls(post, post, shape=(TOK, HC), dtype=DType.FP32)
    T.copy(post, post_out)

    comb = T.compute.mul(rms_res_slice_2, hc_scale_hc_slice_2, shape=(TOK, HC_HC), dtype=DType.FP32)
    comb = T.compute.add(comb, hc_base_slice_2, shape=(TOK, HC_HC), dtype=DType.FP32)
    comb_reshape = T.compute.view(comb, shape=(TOK, HC, HC), dtype=DType.FP32)
    comb_reduce_row = T.compute.reduce_max(comb_reshape, axis=-1, shape=(TOK, HC, 1), dtype=DType.FP32)
    row_brc = T.compute.broadcast(comb_reduce_row, axis=-1, shape=(TOK, HC, HC), dtype=DType.FP32)
    comb_reshape = T.compute.sub(comb_reshape, row_brc, shape=(TOK, HC, HC), dtype=DType.FP32)
    comb_reshape = T.compute.exp(comb_reshape, shape=(TOK, HC, HC), dtype=DType.FP32)
    for _ in T.serial(20):
        comb_reduce_row = T.compute.reduce_sum(comb_reshape, axis=-1, shape=(TOK, HC, 1), dtype=DType.FP32)
        row_brc = T.compute.broadcast(comb_reduce_row, axis=-1, shape=(TOK, HC, HC), dtype=DType.FP32)
        comb_reshape = T.compute.div(comb_reshape, row_brc, shape=(TOK, HC, HC), dtype=DType.FP32)
        comb_reduce_col = T.compute.reduce_sum(comb_reshape, axis=-2, shape=(TOK, 1, HC), dtype=DType.FP32)
        col_brc = T.compute.broadcast(comb_reduce_col, axis=-2, shape=(TOK, HC, HC), dtype=DType.FP32)
        comb_reshape = T.compute.div(comb_reshape, col_brc, shape=(TOK, HC, HC), dtype=DType.FP32)
    T.copy(comb_reshape, comb_out)
