# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

S1, S2, D1, D2, dtype = T.define_symbol(5)

@T.prim_func
def flash_attention(q: T.Tensor((S1, D1), dtype),
                       k: T.Tensor((D1, S2), dtype),
                       v: T.Tensor((S2, D2), dtype),
                       out: T.Tensor((S1, D2), dtype)):
    qk_l0c = T.compute.gemm(q, k, shape=(S1, S2), dtype=dtype)
    qk_ub = T.compute.mul(qk_l0c, qk_l0c, shape=(S1, S2), dtype=dtype)
    reduce_result = T.compute.reduce_max(qk_ub, axis=-1, shape=(S1, 1), dtype=dtype)
    reduce_brc = T.compute.broadcast(reduce_result, axis=-1, shape=(S1, S2), dtype=dtype)
    qk_ub = T.compute.sub(qk_ub, reduce_brc, shape=(S1, S2), dtype=dtype)
    qk_ub = T.compute.exp(qk_ub, shape=(S1, S2), dtype=dtype)
    reduce_result = T.compute.reduce_sum(qk_ub, axis=-1, shape=(S1, 1), dtype=dtype)
    reduce_brc = T.compute.broadcast(reduce_result, axis=-1, shape=(S1, S2), dtype=dtype)
    qk_ub = T.compute.div(qk_ub, reduce_brc, shape=(S1, S2), dtype=dtype)
    out_l0c = T.compute.gemm(qk_ub, v, shape=(S1, D2), dtype=dtype)
    T.copy(out_l0c, out)
