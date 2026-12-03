# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

M1 = M2 = 128

N1 = N2 = 128

M3 = N3 = 128

dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def concat_d(src1: T.Tensor((M1, N1), dtype),
                src2: T.Tensor((M2, N2), dtype),
                output: T.Tensor((M3, N3), dtype)):
    src1_ub = T.compute.view(src1, shape=(M1, N1), dtype=dtype)
    src2_ub = T.compute.view(src2, shape=(M2, N2), dtype=dtype)
    output_ub = T.compute.broadcast(src1_ub, axis=-1, shape=(M3, N3), dtype=dtype)
    output_ub = T.compute.add(output_ub, src2_ub, shape=(M3, N3), dtype=dtype)
    T.copy(output_ub, output)
