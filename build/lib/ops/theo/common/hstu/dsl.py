# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

S1, S2, D1, D2 = 1024, 1024, 128, 80

dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def hstu(q: T.Tensor((S1, D1), dtype),
            k: T.Tensor((D1, S2), dtype),
            v: T.Tensor((S2, D2), dtype),
            out: T.Tensor((S1, D2), dtype)):
    qk = T.compute.gemm(q, k, shape=(S1, S2), dtype=dtype)
    x = T.compute.exp(qk, shape=(S1, S2), dtype=dtype)
    x = T.compute.add(x, x, shape=(S1, S2), dtype=dtype)
    x = T.compute.div(qk, x, shape=(S1, S2), dtype=dtype)
    x = T.compute.mul(x, x, shape=(S1, S2), dtype=dtype)
    out_l0c = T.compute.gemm(x, v, shape=(S1, D2), dtype=dtype)
    T.copy(out_l0c, out)
