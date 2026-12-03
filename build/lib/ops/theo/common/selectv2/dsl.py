# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

M1 = M2 = 128

N1 = N2 = 64

M3 = N3 = 128

M4 = N4 = 128

dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def select_theo(x: T.Tensor((M1, N1), dtype),
                   out: T.Tensor((M2, N2), dtype)):
    x_ub = T.compute.broadcast(x, axis=0, shape=(M2, N2), dtype=dtype)
    cmp_out = T.compute.greater_equal(x_ub, x_ub, shape=(M2, N2), dtype=dtype)
    out_ub = T.compute.select(cmp_out, x_ub, shape=(M2, N2), dtype=dtype)
    T.copy(out_ub, out)
