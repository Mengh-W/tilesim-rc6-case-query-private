# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

d1, d2 = 128, 128

d_type = DType.FP32

mem_loc = MemLoc.GM

r = 1

e = 64

@T.prim_func
def reduce_sum_basic(src: T.Tensor((d1, d2), d_type),
                        dst: T.Tensor((d1, 1), d_type)):
    dst_ub = T.compute.reduce_sum(src, axis=1, shape=(d1, 1), dtype=d_type)
    T.copy(dst_ub, dst)
