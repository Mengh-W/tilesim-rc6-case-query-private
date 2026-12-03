# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

ROW, COL, dtype = T.define_symbol(3)

@T.prim_func
def silu(x: T.Tensor((ROW, COL), dtype),
            out: T.Tensor((ROW, COL), dtype)):
    x_ub = T.compute.view(x, shape=(ROW, COL), dtype=dtype)
    neg = T.compute.muls(x_ub, -1.0)
    expv = T.compute.exp(neg, shape=(ROW, COL), dtype=dtype)
    denom = T.compute.add(expv, expv)
    sig = T.compute.div(expv, denom)
    out_ub = T.compute.mul(x_ub, sig)
    T.copy(out_ub, out)
