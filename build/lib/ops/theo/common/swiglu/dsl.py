# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

i_shape, o_shape, dtype = T.define_symbol(3)

@T.prim_func
def swiglu(x: T.Tensor((i_shape,), dtype),
              out: T.Tensor((o_shape,), dtype)):
    a = T.compute.view(x, shape=(o_shape,), dtype=dtype)
    b = T.compute.view(x, shape=(o_shape,), dtype=dtype)
    neg = T.compute.muls(a, -1.0)
    expv = T.compute.exp(neg, shape=(o_shape,), dtype=dtype)
    denom = T.compute.add(expv, expv)
    sig = T.compute.div(expv, denom)
    gated = T.compute.mul(a, sig)
    out_ub = T.compute.mul(gated, b)
    T.copy(out_ub, out)
