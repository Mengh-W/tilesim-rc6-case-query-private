# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

dtype = DType.FP32

mem_loc = MemLoc.GM

m = 128 * 128

@T.prim_func
def theo_sqrt(src: T.Tensor((m,), dtype),
                 dst: T.Tensor((m,), dtype)):
    dst_ub = T.compute.sqrt(src)
    T.copy(dst_ub, dst)
