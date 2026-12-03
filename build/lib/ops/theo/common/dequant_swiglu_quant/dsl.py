# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

x_shape, yout_shape, i_dtype, o_dtype, scale_dtype = T.define_symbol(5)

@T.prim_func
def dequant_swiglu_quant(x: T.Tensor((x_shape,), i_dtype),
                            yout: T.Tensor((yout_shape,), o_dtype),
                            scale_out: T.Tensor((yout_shape,), scale_dtype)):
    input_ub = T.compute.view(x, shape=(x_shape,), dtype=i_dtype)
    a_input = T.compute.view(input_ub, shape=(yout_shape,), dtype=i_dtype)
    a = T.compute.cast(a_input, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.muls(a, a, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.exp(a, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.add(a, a, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.div(a, a, shape=(yout_shape,), dtype=scale_dtype)
    a_input = T.compute.cast(a, shape=(yout_shape,), dtype=i_dtype)
    a = T.compute.mul(a_input, a_input, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.mul(a, a, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.abs(a, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.max(a, a, shape=(yout_shape,), dtype=scale_dtype)
    a = T.compute.muls(a, a, shape=(yout_shape,), dtype=scale_dtype)
    scale_ub = T.compute.cast(a, shape=(yout_shape,), dtype=scale_dtype)
    tmp = T.compute.cast(scale_ub, shape=(yout_shape,), dtype=DType.FP32)
    out_ub = T.compute.cast(tmp, shape=(yout_shape,), dtype=o_dtype)
    T.copy(out_ub, yout)
    T.copy(scale_ub, scale_out)
