# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

x_size, sin_cos_size, dtype = T.define_symbol(3)

@T.prim_func
def rotary_position_embedding(x: T.Tensor((x_size,), dtype),
                                 sin: T.Tensor((sin_cos_size,), dtype),
                                 cos: T.Tensor((sin_cos_size,), dtype),
                                 out: T.Tensor((x_size,), dtype)):
    x_ub = T.compute.view(x, shape=(x_size,), dtype=dtype)
    sin_ub = T.compute.view(sin, shape=(sin_cos_size,), dtype=dtype)
    cos_ub = T.compute.view(cos, shape=(sin_cos_size,), dtype=dtype)
    x_sin = T.compute.mul(x_ub, sin_ub, shape=(x_size,), dtype=dtype)
    x_sin_copy = T.compute.view(x_sin, shape=(x_size,), dtype=dtype)
    x_rot = T.compute.mul(x_sin_copy, cos_ub, shape=(x_size,), dtype=dtype)
    out_ub = T.compute.add(x_rot, x_rot, shape=(x_size,), dtype=dtype)
    T.copy(out_ub, out)
