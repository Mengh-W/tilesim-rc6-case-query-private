# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

d1, d2 = 128, 128

d_type = DType.FP32

mem_loc = MemLoc.GM

r = 1

e = 64

@T.prim_func
def reduce_max_basic(src: T.Tensor((d1, d2), d_type),
                        dst: T.Tensor((d1, 1), d_type)):
    # 沿 axis=1 归约 [d1,d2] -> [d1,1]：d1 条相互独立的归约，交给成本模型按
    # independent_reductions 拆行计费（移植自 master ReduceMax DSL 重写）。
    dst_ub = T.compute.reduce_max(src, axis=1, shape=(d1, 1), dtype=d_type,
                                  independent_reductions=True)
    T.copy(dst_ub, dst)
