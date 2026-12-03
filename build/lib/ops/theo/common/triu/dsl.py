# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

M1 = M2 = 128

N1 = N2 = 64

dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def triu(src1: T.Tensor((M1, N1), dtype),
            output: T.Tensor((M2, N2), dtype)):
    half_src = T.compute.view(src1, shape=(M1, N1 // 2), dtype=dtype)
    output_ub = T.compute.broadcast(half_src, axis=-1, shape=(M2, N2), dtype=dtype)
    T.copy(output_ub, output)
