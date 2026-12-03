# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

m, k, n = [128] * 3

d_type = DType.FP32

@T.prim_func
def theo_addmm(input_bias: T.Tensor((m, n), d_type),
                  input1: T.Tensor((m, k), d_type),
                  input2: T.Tensor((k, n), d_type),
                  output: T.Tensor((m, n), d_type)):
    temp_value = T.compute.gemm(input1, input2, shape=(m, n), dtype=d_type)
    output_ub = T.compute.add(temp_value, input_bias, shape=(m, n), dtype=d_type)
    T.copy(output_ub, output)
