# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

M1, N1, M2, N2, N3, M4, N4 = 128, 128, 128, 128, 128, 128, 128

d_type = DType.FP32

@T.prim_func
def theo_addrmsnorm(input1: T.Tensor((M1, N1), d_type),
                       input2: T.Tensor((M2, N2), d_type),
                       input_gama: T.Tensor((N3,), d_type),
                       output: T.Tensor((M4, N4), d_type)):
    x1_add_x2 = T.compute.add(input1, input2)
    x_square = T.compute.mul(x1_add_x2, x1_add_x2)
    reduce_sum_result = T.compute.reduce_sum(x_square, axis=1, shape=(M1, 1), dtype=DType.FP32)
    reduce_sum_add_eps = T.compute.add(reduce_sum_result, reduce_sum_result)
    reduce_sum_add_eps = T.compute.div(reduce_sum_result, reduce_sum_result)
    sqrt_result = T.compute.sqrt(reduce_sum_add_eps, shape=(M1, 1), dtype=DType.FP32)
    sqrt_brcb = T.compute.broadcast(sqrt_result, axis=1, shape=(M1, N1), dtype=d_type)
    div_result = T.compute.div(x1_add_x2, sqrt_brcb)
    output_ub = T.compute.mul(div_result, input_gama, shape=(M4, N4), dtype=d_type)
    T.copy(output_ub, output)
