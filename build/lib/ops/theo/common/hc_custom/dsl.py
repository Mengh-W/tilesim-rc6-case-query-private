# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from __future__ import annotations
from core.frontend.dsl import T
from core.common import DType

N, T_LEN, HC, HC_2, D, HC_D, MIX_HC, HC_HC, dtype = T.define_symbol(9)

def _sigmoid_like(x, shape):
    x = T.compute.muls(x, -1.0, shape=shape, dtype=DType.FP32)
    x = T.compute.exp(x, shape=shape, dtype=DType.FP32)
    x = T.compute.add(x, x, shape=shape, dtype=DType.FP32)
    return T.compute.div(x, x, shape=shape, dtype=DType.FP32)

def _sinkhorn_20(comb):
    row = T.compute.reduce_max(comb, axis=-1, shape=(T_LEN, HC, 1), dtype=DType.FP32)
    row = T.compute.broadcast(row, axis=-1, shape=(T_LEN, HC, HC), dtype=DType.FP32)
    comb = T.compute.sub(comb, row, shape=(T_LEN, HC, HC), dtype=DType.FP32)
    comb = T.compute.exp(comb, shape=(T_LEN, HC, HC), dtype=DType.FP32)
    for _ in T.serial(20):
        row = T.compute.reduce_sum(comb, axis=-1, shape=(T_LEN, HC, 1), dtype=DType.FP32)
        row = T.compute.broadcast(row, axis=-1, shape=(T_LEN, HC, HC), dtype=DType.FP32)
        comb = T.compute.div(comb, row, shape=(T_LEN, HC, HC), dtype=DType.FP32)
        col = T.compute.reduce_sum(comb, axis=-2, shape=(T_LEN, 1, HC), dtype=DType.FP32)
        col = T.compute.broadcast(col, axis=-2, shape=(T_LEN, HC, HC), dtype=DType.FP32)
        comb = T.compute.div(comb, col, shape=(T_LEN, HC, HC), dtype=DType.FP32)
    return comb

@T.prim_func
def hc_pre(
    x: T.Tensor((T_LEN, HC, D), dtype),
    hc_fn: T.Tensor((MIX_HC, HC_D), dtype),
    hc_scale: T.Tensor((3,), dtype),
    hc_base: T.Tensor((MIX_HC,), dtype),
    y_out: T.Tensor((T_LEN, D), dtype),
    post_out: T.Tensor((T_LEN, HC), DType.FP32),
    comb_out: T.Tensor((T_LEN, HC, HC), DType.FP32),
):
    x_2d = T.compute.view(x, shape=(T_LEN, HC_D), dtype=dtype)
    x_fp32 = T.compute.cast(x_2d, shape=(T_LEN, HC_D), dtype=DType.FP32)
    sqr = T.compute.mul(x_fp32, x_fp32, shape=(T_LEN, HC_D), dtype=DType.FP32)
    rms = T.compute.reduce_sum(sqr, axis=-1, shape=(T_LEN, 1), dtype=DType.FP32)
    rms = T.compute.muls(rms, 1.0, shape=(T_LEN, 1), dtype=DType.FP32)
    rms = T.compute.add(rms, rms, shape=(T_LEN, 1), dtype=DType.FP32)
    rms = T.compute.sqrt(rms, shape=(T_LEN, 1), dtype=DType.FP32)

    hc_fn_t = T.compute.view(hc_fn, shape=(HC_D, MIX_HC), dtype=dtype)
    mm = T.compute.gemm(x_fp32, hc_fn_t, shape=(T_LEN, MIX_HC), dtype=DType.FP32)
    mixes = T.compute.div(mm, rms, shape=(T_LEN, MIX_HC), dtype=DType.FP32)
    scale = T.compute.broadcast(hc_scale, axis=0, shape=(3, HC), dtype=DType.FP32)
    base = T.compute.view(hc_base, shape=(MIX_HC,), dtype=DType.FP32)

    pre = T.compute.view(mixes, offsets=(0, 0), shape=(T_LEN, HC), dtype=DType.FP32)
    pre_scale = T.compute.view(scale, offsets=(0, 0), shape=(1, HC), dtype=DType.FP32)
    pre_base = T.compute.view(base, offsets=(0,), shape=(1, HC), dtype=DType.FP32)
    pre = T.compute.mul(pre, pre_scale, shape=(T_LEN, HC), dtype=DType.FP32)
    pre = T.compute.add(pre, pre_base, shape=(T_LEN, HC), dtype=DType.FP32)
    pre = _sigmoid_like(pre, (T_LEN, HC))
    pre = T.compute.add(pre, pre, shape=(T_LEN, HC), dtype=DType.FP32)
    pre_2d = T.compute.broadcast(pre, axis=-1, shape=(T_LEN, HC_D), dtype=DType.FP32)
    y_fp32 = T.compute.mul(pre_2d, x_fp32, shape=(T_LEN, HC_D), dtype=DType.FP32)
    y_fp32 = T.compute.reduce_sum(y_fp32, axis=-2, shape=(T_LEN, D), dtype=DType.FP32)
    y = T.compute.cast(y_fp32, shape=(T_LEN, D), dtype=dtype)
    T.copy(y, y_out)

    post = T.compute.view(mixes, offsets=(0, HC), shape=(T_LEN, HC), dtype=DType.FP32)
    post_scale = T.compute.view(scale, offsets=(1, 0), shape=(1, HC), dtype=DType.FP32)
    post_base = T.compute.view(base, offsets=(HC,), shape=(1, HC), dtype=DType.FP32)
    post = T.compute.mul(post, post_scale, shape=(T_LEN, HC), dtype=DType.FP32)
    post = T.compute.add(post, post_base, shape=(T_LEN, HC), dtype=DType.FP32)
    post = _sigmoid_like(post, (T_LEN, HC))
    post = T.compute.muls(post, 2.0, shape=(T_LEN, HC), dtype=DType.FP32)
    T.copy(post, post_out)

    comb = T.compute.view(mixes, offsets=(0, 2 * HC), shape=(T_LEN, HC_HC), dtype=DType.FP32)
    comb_scale = T.compute.view(scale, offsets=(2, 0), shape=(1, HC), dtype=DType.FP32)
    comb_scale = T.compute.broadcast(comb_scale, axis=-1, shape=(T_LEN, HC_HC), dtype=DType.FP32)
    comb_base = T.compute.view(base, offsets=(2 * HC,), shape=(T_LEN, HC_HC), dtype=DType.FP32)
    comb = T.compute.mul(comb, comb_scale, shape=(T_LEN, HC_HC), dtype=DType.FP32)
    comb = T.compute.add(comb, comb_base, shape=(T_LEN, HC_HC), dtype=DType.FP32)
    comb = T.compute.view(comb, shape=(T_LEN, HC, HC), dtype=DType.FP32)
    comb = _sinkhorn_20(comb)
    T.copy(comb, comb_out)

@T.prim_func
def hc_pre_triton(
    x: T.Tensor((T_LEN, HC, D), dtype),
    hc_fn: T.Tensor((MIX_HC, HC_D), dtype),
    hc_scale: T.Tensor((3,), dtype),
    hc_base: T.Tensor((MIX_HC,), dtype),
    y_out: T.Tensor((T_LEN, D), dtype),
    post_out: T.Tensor((T_LEN, HC), DType.FP32),
    comb_out: T.Tensor((T_LEN, HC, HC), DType.FP32),
):
    # Triton version uses the same logical pre/sinkhorn/post flow, but old code
    # modeled explicit reshape/slice steps. The v2 model keeps those as views.
    x_2d = T.compute.view(x, shape=(T_LEN, HC_D), dtype=dtype)
    x_fp32 = T.compute.cast(x_2d, shape=(T_LEN, HC_D), dtype=DType.FP32)
    sqr = T.compute.mul(x_fp32, x_fp32, shape=(T_LEN, HC_D), dtype=DType.FP32)
    x_mean = T.compute.reduce_sum(sqr, axis=-1, shape=(T_LEN, 1), dtype=DType.FP32)
    x_mean = T.compute.div(x_mean, x_mean, shape=(T_LEN, 1), dtype=DType.FP32)
    x_mean = T.compute.add(x_mean, x_mean, shape=(T_LEN, 1), dtype=DType.FP32)
    rms = T.compute.sqrt(x_mean, shape=(T_LEN, 1), dtype=DType.FP32)
    fn_t = T.compute.view(hc_fn, shape=(HC_D, MIX_HC), dtype=dtype)
    mm = T.compute.gemm(x_fp32, fn_t, shape=(T_LEN, MIX_HC), dtype=DType.FP32)
    mixes = T.compute.div(mm, rms, shape=(T_LEN, MIX_HC), dtype=DType.FP32)
    scale = T.compute.broadcast(hc_scale, axis=0, shape=(3, HC), dtype=DType.FP32)
    base = T.compute.view(hc_base, shape=(MIX_HC,), dtype=DType.FP32)

    pre = T.compute.view(mixes, offsets=(0, 0), shape=(T_LEN, HC), dtype=DType.FP32)
    pre_scale = T.compute.view(scale, offsets=(0, 0), shape=(1, HC), dtype=DType.FP32)
    pre_base = T.compute.view(base, offsets=(0,), shape=(1, HC), dtype=DType.FP32)
    pre = T.compute.mul(pre, pre_scale, shape=(T_LEN, HC), dtype=DType.FP32)
    pre = T.compute.add(pre, pre_base, shape=(T_LEN, HC), dtype=DType.FP32)
    pre = _sigmoid_like(pre, (T_LEN, HC))
    T.copy(pre, post_out)

    post = T.compute.view(mixes, offsets=(0, HC), shape=(T_LEN, HC), dtype=DType.FP32)
    post_scale = T.compute.view(scale, offsets=(1, 0), shape=(1, HC), dtype=DType.FP32)
    post_base = T.compute.view(base, offsets=(HC,), shape=(1, HC), dtype=DType.FP32)
    post = T.compute.mul(post, post_scale, shape=(T_LEN, HC), dtype=DType.FP32)
    post = T.compute.add(post, post_base, shape=(T_LEN, HC), dtype=DType.FP32)
    post = _sigmoid_like(post, (T_LEN, HC))
    post = T.compute.muls(post, 2.0, shape=(T_LEN, HC), dtype=DType.FP32)
    T.copy(post, post_out)

    comb = T.compute.view(mixes, offsets=(0, 2 * HC), shape=(T_LEN, HC_HC), dtype=DType.FP32)
    comb = T.compute.view(comb, shape=(T_LEN, HC, HC), dtype=DType.FP32)
    comb = _sinkhorn_20(comb)
    T.copy(comb, comb_out)
    pre_2d = T.compute.broadcast(pre, axis=-1, shape=(T_LEN, HC_D), dtype=DType.FP32)
    y = T.compute.mul(pre_2d, x_fp32, shape=(T_LEN, HC_D), dtype=DType.FP32)
    y = T.compute.reduce_sum(y, axis=-2, shape=(T_LEN, D), dtype=DType.FP32)
    y = T.compute.cast(y, shape=(T_LEN, D), dtype=dtype)
    T.copy(y, y_out)

@T.prim_func
def hc_post_triton(
    post: T.Tensor((T_LEN, HC), DType.FP32),
    x: T.Tensor((T_LEN, D), DType.FP32),
    comb: T.Tensor((T_LEN, HC, HC), dtype),
    res: T.Tensor((T_LEN, HC, D), dtype),
    y: T.Tensor((T_LEN, HC, D), DType.FP32),
):
    post = T.compute.broadcast(post, axis=-1, shape=(T_LEN, HC, D), dtype=DType.FP32)
    x = T.compute.broadcast(x, axis=1, shape=(T_LEN, HC, D), dtype=DType.FP32)
    term = T.compute.mul(post, x, shape=(T_LEN, HC, D), dtype=DType.FP32)
    comb = T.compute.broadcast(comb, axis=-1, shape=(T_LEN, HC, HC_D), dtype=DType.FP32)
    res = T.compute.broadcast(res, axis=1, shape=(T_LEN, HC, HC_D), dtype=DType.FP32)
    acc = T.compute.mul(comb, res, shape=(T_LEN, HC, HC_D), dtype=DType.FP32)
    acc = T.compute.reduce_sum(acc, axis=-2, shape=(T_LEN, HC, D), dtype=DType.FP32)
    out = T.compute.add(term, acc, shape=(T_LEN, HC, D), dtype=DType.FP32)
    T.copy(out, y)

@T.prim_func
def hc_tilelang_pre_gemm(
    res: T.Tensor((N, HC, D), dtype),
    hc_fn: T.Tensor((MIX_HC, HC_D), dtype),
    frag_out: T.Tensor((N, MIX_HC), DType.FP32),
    sqrsum_out: T.Tensor((N, 1), DType.FP32),
):
    res_flat = T.compute.view(res, shape=(N, HC_D), dtype=dtype)
    res_fp32 = T.compute.cast(res_flat, shape=(N, HC_D), dtype=DType.FP32)
    fn_t = T.compute.view(hc_fn, shape=(HC_D, MIX_HC), dtype=dtype)
    frag = T.compute.gemm(res_fp32, fn_t, shape=(N, MIX_HC), dtype=DType.FP32)
    sqr = T.compute.mul(res_fp32, res_fp32, shape=(N, HC_D), dtype=DType.FP32)
    sqrsum = T.compute.reduce_sum(sqr, axis=-1, shape=(N, 1), dtype=DType.FP32)
    T.copy(frag, frag_out)
    T.copy(sqrsum, sqrsum_out)

@T.prim_func
def hc_tilelang_pre_fused(
    frag: T.Tensor((N, MIX_HC), DType.FP32),
    sqrsum: T.Tensor((N, 1), DType.FP32),
    res: T.Tensor((N, HC, D), dtype),
    hc_scale: T.Tensor((3,), dtype),
    hc_base: T.Tensor((MIX_HC,), dtype),
    y_out: T.Tensor((N, D), dtype),
    post_out: T.Tensor((N, HC), DType.FP32),
    comb_out: T.Tensor((N, HC, HC), DType.FP32),
):
    inv = T.compute.sqrt(sqrsum, shape=(N, 1), dtype=DType.FP32)
    mixes = T.compute.div(frag, inv, shape=(N, MIX_HC), dtype=DType.FP32)
    scale = T.compute.broadcast(hc_scale, axis=0, shape=(3, HC), dtype=DType.FP32)
    base = T.compute.view(hc_base, shape=(MIX_HC,), dtype=DType.FP32)
    pre = T.compute.view(mixes, offsets=(0, 0), shape=(N, HC), dtype=DType.FP32)
    pre_scale = T.compute.view(scale, offsets=(0, 0), shape=(1, HC), dtype=DType.FP32)
    pre_base = T.compute.view(base, offsets=(0,), shape=(1, HC), dtype=DType.FP32)
    pre = T.compute.mul(pre, pre_scale, shape=(N, HC), dtype=DType.FP32)
    pre = T.compute.add(pre, pre_base, shape=(N, HC), dtype=DType.FP32)
    post = T.compute.view(mixes, offsets=(0, HC), shape=(N, HC), dtype=DType.FP32)
    T.copy(post, post_out)
    comb = T.compute.view(mixes, offsets=(0, 2 * HC), shape=(N, HC, HC), dtype=DType.FP32)
    T.copy(comb, comb_out)
    res_flat = T.compute.view(res, shape=(N, HC_D), dtype=dtype)
    res_fp32 = T.compute.cast(res_flat, shape=(N, HC_D), dtype=DType.FP32)
    pre = T.compute.broadcast(pre, axis=-1, shape=(N, HC_D), dtype=DType.FP32)
    y = T.compute.mul(pre, res_fp32, shape=(N, HC_D), dtype=DType.FP32)
    y = T.compute.reduce_sum(y, axis=-2, shape=(N, D), dtype=DType.FP32)
    y = T.compute.cast(y, shape=(N, D), dtype=dtype)
    T.copy(y, y_out)

@T.prim_func
def hc_tilelang_post(
    x: T.Tensor((N, HC, D), dtype),
    res: T.Tensor((N, HC, D), dtype),
    post: T.Tensor((N, HC), DType.FP32),
    comb: T.Tensor((N, HC, HC), DType.FP32),
    out: T.Tensor((N, HC, D), dtype),
):
    post = T.compute.broadcast(post, axis=-1, shape=(N, HC, D), dtype=DType.FP32)
    x_fp32 = T.compute.cast(x, shape=(N, HC, D), dtype=DType.FP32)
    term1 = T.compute.mul(post, x_fp32, shape=(N, HC, D), dtype=DType.FP32)
    comb = T.compute.broadcast(comb, axis=-1, shape=(N, HC, HC_D), dtype=DType.FP32)
    res = T.compute.broadcast(res, axis=1, shape=(N, HC, HC_D), dtype=DType.FP32)
    res = T.compute.cast(res, shape=(N, HC, HC_D), dtype=DType.FP32)
    term2 = T.compute.mul(comb, res, shape=(N, HC, HC_D), dtype=DType.FP32)
    term2 = T.compute.reduce_sum(term2, axis=-2, shape=(N, HC, D), dtype=DType.FP32)
    out_fp32 = T.compute.add(term1, term2, shape=(N, HC, D), dtype=DType.FP32)
    out_bf16 = T.compute.cast(out_fp32, shape=(N, HC, D), dtype=dtype)
    T.copy(out_bf16, out)

@T.prim_func
def hc_unfused(
    res: T.Tensor((N, HC, D), dtype),
    res_2: T.Tensor((N, HC, D), dtype),
    hc_fn: T.Tensor((MIX_HC, HC_D), dtype),
    hc_scale: T.Tensor((3,), dtype),
    hc_base: T.Tensor((MIX_HC,), dtype),
    y_out: T.Tensor((N, D), dtype),
    post_out: T.Tensor((N, HC), dtype),
    comb_out: T.Tensor((N, HC, HC), dtype),
):
    x = T.compute.view(res, shape=(N, HC_D), dtype=dtype)
    sqr = T.compute.mul(x, x, shape=(N, HC_D), dtype=dtype)
    rms = T.compute.reduce_sum(sqr, axis=-1, shape=(N, 1), dtype=dtype)
    rms = T.compute.div(rms, rms, shape=(N, 1), dtype=dtype)
    rms = T.compute.add(rms, rms, shape=(N, 1), dtype=dtype)
    rms = T.compute.sqrt(rms, shape=(N, 1), dtype=dtype)

    x_2 = T.compute.view(res_2, shape=(N, HC_D), dtype=dtype)
    fn_t = T.compute.view(hc_fn, shape=(HC_D, MIX_HC), dtype=dtype)
    mm = T.compute.gemm(x_2, fn_t, shape=(N, MIX_HC), dtype=dtype)
    mixes = T.compute.div(mm, rms, shape=(N, MIX_HC), dtype=dtype)
    scale = T.compute.broadcast(hc_scale, axis=0, shape=(3, HC), dtype=dtype)
    base = T.compute.view(hc_base, shape=(MIX_HC,), dtype=dtype)

    pre = T.compute.view(mixes, offsets=(0, 0), shape=(N, HC), dtype=dtype)
    pre_scale = T.compute.view(scale, offsets=(0, 0), shape=(1, HC), dtype=dtype)
    pre_base = T.compute.view(base, offsets=(0,), shape=(1, HC), dtype=dtype)
    pre = T.compute.mul(pre, pre_scale, shape=(N, HC), dtype=dtype)
    pre = T.compute.add(pre, pre_base, shape=(N, HC), dtype=dtype)
    pre = T.compute.broadcast(pre, axis=-1, shape=(N, HC_D), dtype=dtype)
    y = T.compute.mul(pre, x, shape=(N, HC_D), dtype=dtype)
    y = T.compute.reduce_sum(y, axis=-2, shape=(N, D), dtype=dtype)
    T.copy(y, y_out)

    post = T.compute.view(mixes, offsets=(0, HC), shape=(N, HC), dtype=dtype)
    post_scale = T.compute.view(scale, offsets=(1, 0), shape=(1, HC), dtype=dtype)
    post_base = T.compute.view(base, offsets=(HC,), shape=(1, HC), dtype=dtype)
    post = T.compute.mul(post, post_scale, shape=(N, HC), dtype=dtype)
    post = T.compute.add(post, post_base, shape=(N, HC), dtype=dtype)
    T.copy(post, post_out)

    comb = T.compute.view(mixes, offsets=(0, 2 * HC), shape=(N, HC, HC), dtype=dtype)
    for _ in T.serial(20):
        row = T.compute.reduce_sum(comb, axis=-1, shape=(N, HC, 1), dtype=dtype)
        row = T.compute.broadcast(row, axis=-1, shape=(N, HC, HC), dtype=dtype)
        comb = T.compute.div(comb, row, shape=(N, HC, HC), dtype=dtype)
        col = T.compute.reduce_sum(comb, axis=-2, shape=(N, 1, HC), dtype=dtype)
        col = T.compute.broadcast(col, axis=-2, shape=(N, HC, HC), dtype=dtype)
        comb = T.compute.div(comb, col, shape=(N, HC, HC), dtype=dtype)
    T.copy(comb, comb_out)
