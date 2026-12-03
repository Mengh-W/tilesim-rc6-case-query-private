# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

m, dtype = T.define_symbol(2)

@T.prim_func
def add(src1: T.Tensor((m,), dtype),
           src2: T.Tensor((m,), dtype),
           dst: T.Tensor((m,), dtype)):
    dst_ub = T.compute.add(src1, src2)
    T.copy(dst_ub, dst)
