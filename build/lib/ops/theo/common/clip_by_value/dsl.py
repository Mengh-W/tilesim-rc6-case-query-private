# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

M1 = M2 = 128

N1 = N2 = 64

dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def clip_by_value(src1: T.Tensor((M1, N1), dtype),
                     output: T.Tensor((M2, N2), dtype)):
    max_ub = T.compute.max(src1, src1)
    output_ub = T.compute.min(max_ub, max_ub, shape=(M2, N2), dtype=dtype)
    T.copy(output_ub, output)
