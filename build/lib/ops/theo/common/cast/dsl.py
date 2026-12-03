# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

a, dtype_i, dtype_o = T.define_symbol(3)

@T.prim_func
def cast(src1: T.Tensor((a,), dtype_i),
            output: T.Tensor((a,), dtype_o)):
    output_ub = T.compute.cast(src1, shape=(a,), dtype=dtype_o)
    T.copy(output_ub, output)
