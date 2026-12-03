# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

S, H, D, COFF_D, CUTOFF, SC, R, COFF_R, HALF_DR, DR, should_compress, is_prefill = T.define_symbol(12)

@T.prim_func
def compressor(x: T.Tensor((S, H), DType.FP16),
                  W_kv: T.Tensor((H, COFF_D), DType.FP16),
                  W_gate: T.Tensor((H, COFF_D), DType.FP16),
                  ape: T.Tensor((R, COFF_D), DType.FP32),
                  eps: T.Tensor((1,), DType.FP32),
                  weight: T.Tensor((D,), DType.FP32),
                  kv_reduce_out: T.Tensor((SC, D), DType.FP32),
                  kv_cutoff_out: T.Tensor((SC, COFF_R, D), DType.FP32),
                  score_cutoff_out: T.Tensor((SC, COFF_R, D), DType.FP32)):
    kv = T.compute.gemm(x, W_kv, shape=(S, COFF_D), dtype=DType.FP32)
    score = T.compute.gemm(x, W_gate, shape=(S, COFF_D), dtype=DType.FP32)
    score = T.compute.add(score, ape, shape=(S, COFF_D), dtype=DType.FP32)

    if not is_prefill:
        score_cutoff_ub = T.compute.view(score, shape=(1, COFF_D), dtype=DType.FP32)
        kv_cutoff_ub = T.compute.view(kv, shape=(1, COFF_D), dtype=DType.FP32)
    else:
        score_cutoff = T.compute.view(score, shape=(SC, COFF_R, D), dtype=DType.FP32)
        kv_cutoff = T.compute.view(kv, shape=(SC, COFF_R, D), dtype=DType.FP32)
        score_cutoff_ub = T.compute.view(score_cutoff, shape=(SC, COFF_R, D), dtype=DType.FP32)
        kv_cutoff_ub = T.compute.view(kv_cutoff, shape=(SC, COFF_R, D), dtype=DType.FP32)

    if is_prefill or should_compress:
        reduce_score = T.compute.reduce_max(score_cutoff_ub, axis=-2, shape=(SC, 1, D), dtype=DType.FP32)
        score_brcb = T.compute.broadcast(reduce_score, axis=-2, shape=(SC, COFF_R, D), dtype=DType.FP32)
        score_cutoff_ub = T.compute.sub(score_cutoff_ub, score_brcb, shape=(SC, COFF_R, D), dtype=DType.FP32)
        score_cutoff_ub = T.compute.exp(score_cutoff_ub, shape=(SC, COFF_R, D), dtype=DType.FP32)
        reduce_score = T.compute.reduce_sum(score_cutoff_ub, axis=-2, shape=(SC, 1, D), dtype=DType.FP32)
        score_brcb = T.compute.broadcast(reduce_score, axis=-2, shape=(SC, COFF_R, D), dtype=DType.FP32)
        score_cutoff_ub = T.compute.div(score_cutoff_ub, score_brcb, shape=(SC, COFF_R, D), dtype=DType.FP32)

    if should_compress:
        kv_cutoff_ub = T.compute.mul(kv_cutoff_ub, score_cutoff_ub, shape=(SC, COFF_R, D), dtype=DType.FP32)
        kv_reduce = T.compute.reduce_sum(kv_cutoff_ub, axis=-2, shape=(SC, D), dtype=DType.FP32)
        kv_square = T.compute.mul(kv_reduce, kv_reduce, shape=(SC, D), dtype=DType.FP32)
        kv_d_reduce = T.compute.reduce_sum(kv_square, axis=-1, shape=(SC, 1), dtype=DType.FP32)
        kv_d_reduce = T.compute.muls(kv_d_reduce, kv_d_reduce, shape=(SC, 1), dtype=DType.FP32)
        kv_d_reduce = T.compute.add(kv_d_reduce, eps, shape=(SC, 1), dtype=DType.FP32)
        kv_d_reduce = T.compute.sqrt(kv_d_reduce, shape=(SC, 1), dtype=DType.FP32)
        denominator = T.compute.div(kv_d_reduce, kv_d_reduce, shape=(SC, 1), dtype=DType.FP32)
        denominator = T.compute.broadcast(denominator, axis=-1, shape=(SC, D), dtype=DType.FP32)
        kv_reduce = T.compute.mul(denominator, kv_reduce, shape=(SC, D), dtype=DType.FP32)
        kv_reduce = T.compute.mul(kv_reduce, weight, shape=(SC, D), dtype=DType.FP32)

        kv_real = T.compute.view(kv_reduce, shape=(SC, HALF_DR), dtype=DType.FP32)
        kv_imag = T.compute.view(kv_reduce, offsets=(0, HALF_DR), shape=(SC, HALF_DR), dtype=DType.FP32)
        freq_sin = T.compute.view(ape, shape=(SC, HALF_DR), dtype=DType.FP32)
        freq_cos = T.compute.view(ape, offsets=(0, HALF_DR), shape=(SC, HALF_DR), dtype=DType.FP32)
        out_real = T.compute.mul(kv_real, freq_cos, shape=(SC, HALF_DR), dtype=DType.FP32)
        out_tmp = T.compute.mul(kv_imag, freq_sin, shape=(SC, HALF_DR), dtype=DType.FP32)
        out_real = T.compute.sub(out_real, out_tmp, shape=(SC, HALF_DR), dtype=DType.FP32)
        out_imag = T.compute.mul(kv_real, freq_sin, shape=(SC, HALF_DR), dtype=DType.FP32)
        out_tmp = T.compute.mul(kv_imag, freq_cos, shape=(SC, HALF_DR), dtype=DType.FP32)
        out_imag = T.compute.add(out_imag, out_tmp, shape=(SC, HALF_DR), dtype=DType.FP32)
        T.copy(kv_reduce, kv_reduce_out)

    T.copy(kv_cutoff_ub, kv_cutoff_out)
    T.copy(score_cutoff_ub, score_cutoff_out)
