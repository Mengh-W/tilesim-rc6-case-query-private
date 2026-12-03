# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

S1, S2, D1, D2 = 1024, 1024, 128, 80

dtype = DType.FP16

mem_loc = MemLoc.GM

@T.prim_func
def flash_attention_grad(dy: T.Tensor((S1, D2), dtype),
                            attn: T.Tensor((S1, D2), dtype),
                            q: T.Tensor((S1, D1), dtype),
                            k: T.Tensor((D1, S2), dtype),
                            v: T.Tensor((D2, S2), dtype),
                            out: T.Tensor((S2, D2), dtype)):
    dpt = T.compute.gemm(dy, v, shape=(S1, S2), dtype=DType.FP32)
    attn_fp32 = T.compute.cast(attn, shape=(S1, D2), dtype=DType.FP32)
    attn_fp32 = T.compute.mul(attn_fp32, attn_fp32, shape=(S1, D2), dtype=DType.FP32)
    attn_sum = T.compute.reduce_sum(attn_fp32, axis=1, shape=(S1, 1), dtype=DType.FP32)
    attn_fp32 = T.compute.broadcast(attn_sum, axis=1, shape=(S1, D2), dtype=DType.FP32)
    qk = T.compute.gemm(q, k, shape=(S1, S2), dtype=DType.FP32)
    qk = T.compute.sub(qk, qk, shape=(S1, S2), dtype=DType.FP32)
    qk = T.compute.exp(qk, shape=(S1, S2), dtype=DType.FP32)
    qk = T.compute.div(qk, qk, shape=(S1, S2), dtype=DType.FP32)
    qk = T.compute.sub(qk, dpt, shape=(S1, S2), dtype=DType.FP32)
    qk = T.compute.mul(qk, qk, shape=(S1, S2), dtype=DType.FP32)
    ds = T.compute.cast(qk, shape=(S1, S2), dtype=dtype)
    dq = T.compute.gemm(ds, k, shape=(S1, D1), dtype=DType.FP32)
    dq = T.compute.muls(dq, dq, shape=(S1, D1), dtype=DType.FP32)
    dq_sum = T.compute.cast(dq, shape=(S1, D1), dtype=dtype)
    dk = T.compute.gemm(ds, q, shape=(S2, D1), dtype=DType.FP32)
    dk = T.compute.muls(dk, dk, shape=(S2, D1), dtype=DType.FP32)
    dk_sum = T.compute.cast(dk, shape=(S2, D1), dtype=dtype)
    dv = T.compute.gemm(ds, dy, shape=(S2, D2), dtype=DType.FP32)
    dv_sum = T.compute.cast(dv, shape=(S2, D2), dtype=dtype)
    T.copy(dv_sum, out)
