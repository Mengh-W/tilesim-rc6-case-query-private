# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

m, n, k, d_type = T.define_symbol(4)

@T.prim_func
def matmul(src1: T.Tensor((m, k), d_type),
              src2: T.Tensor((k, n), d_type),
              output: T.Tensor((m, n), d_type)):
    output_l0c = T.compute.gemm(src1, src2, shape=(m, n), dtype=d_type)
    T.copy(output_l0c, output)
