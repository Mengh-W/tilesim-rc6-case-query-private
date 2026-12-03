# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

a, dtype = T.define_symbol(2)

@T.prim_func
def transpose(x: T.Tensor((a,), dtype),
                 out: T.Tensor((a,), dtype)):
    out_ub = T.compute.view(x, shape=(a,), dtype=dtype)
    T.copy(out_ub, out)
