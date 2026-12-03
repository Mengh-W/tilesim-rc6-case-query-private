# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

a, b, c, dtype = T.define_symbol(4)

@T.prim_func
def index(self: T.Tensor((a,), dtype),
             indices: T.Tensor((b,), DType.INT32),
             out: T.Tensor((c,), dtype)):
    indices_ub = T.compute.view(indices, shape=(b,), dtype=DType.INT32)
    out_ub = T.compute.broadcast(indices_ub, axis=0, shape=(c,), dtype=dtype)
    T.copy(out_ub, out)
