# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

dtype, m = T.define_symbol(2)

@T.prim_func
def theo_abs(src: T.Tensor((m,), dtype),
                dst: T.Tensor((m,), dtype)):
    dst_ub = T.compute.abs(src)
    T.copy(dst_ub, dst)
