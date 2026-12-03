# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

i_shape, dtype = T.define_symbol(2)

@T.prim_func
def sigmoid(x: T.Tensor((i_shape,), dtype),
               out: T.Tensor((i_shape,), dtype)):
    input_ub = T.compute.view(x, shape=(i_shape,), dtype=dtype)
    neg = T.compute.muls(input_ub, -1.0)
    expv = T.compute.exp(neg, shape=(i_shape,), dtype=dtype)
    denom = T.compute.add(expv, expv)
    out_ub = T.compute.div(expv, denom)
    T.copy(out_ub, out)
