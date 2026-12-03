# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

d1, d2, d_type, out_type = T.define_symbol(4)


@T.prim_func
def argmax_basic(src: T.Tensor((d1, d2), d_type),
                 out: T.Tensor((d1, 1), out_type)):
    # 沿 axis=1 归约取最大（索引语义不建模，REDUCE_MAX 代理），输出 INT64。
    dst = T.compute.reduce_max(src, axis=1, shape=(d1, 1), dtype=out_type)
    T.copy(dst, out)
