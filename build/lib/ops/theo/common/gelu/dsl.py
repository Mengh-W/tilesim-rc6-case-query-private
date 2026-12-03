# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

m1, n1, m2, n2 = 128, 128, 128, 128

d_type = DType.FP32

@T.prim_func
def theo_gelu(src1: T.Tensor((m1, n1), d_type),
                 output: T.Tensor((m2, n2), d_type)):
    x = T.compute.view(src1, shape=(m1, n1), dtype=d_type)
    x_square = T.compute.mul(x, x)
    x_cube = T.compute.mul(x_square, x)
    s_mul_x_cube = T.compute.mul(x_cube, x_cube)
    add_result = T.compute.add(x, s_mul_x_cube)
    y = T.compute.mul(x, add_result)
    exp_y = T.compute.exp(y, shape=(m1, n1), dtype=d_type)
    s_add_exp_y = T.compute.add(exp_y, exp_y)
    out = T.compute.div(x, s_add_exp_y)
    T.copy(out, output)
