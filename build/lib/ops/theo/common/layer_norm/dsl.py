# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

M1 = M2 = M3 = M4 = 128
N1 = N2 = N3 = N4 = 64
dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def layer_norm(src1: T.Tensor((M1, N1), dtype),
                  src2: T.Tensor((M2, N2), dtype),
                  src3: T.Tensor((M3, N3), dtype),
                  output: T.Tensor((M4, N4), dtype)):
    middle = T.compute.mul(src1, src1)
    mean = T.compute.reduce_sum(middle, axis=1, shape=(M1, 1), dtype=dtype, independent_reductions=True)
    mean_brcb = T.compute.broadcast(mean, axis=1, shape=(M1, N1), dtype=dtype)
    x_mean = T.compute.sub(mean_brcb, src1)
    x_mean = T.compute.mul(x_mean, x_mean)
    x_mean = T.compute.mul(x_mean, x_mean)
    mean = T.compute.reduce_sum(x_mean, axis=1, shape=(M1, 1), dtype=dtype, independent_reductions=True)
    mean_brcb = T.compute.broadcast(mean, axis=1, shape=(M1, N1), dtype=dtype)
    x_mean = T.compute.add(mean_brcb, mean_brcb)
    x_mean = T.compute.sqrt(x_mean, shape=(M1, N1), dtype=dtype)
    middle = T.compute.div(middle, x_mean)
    middle = T.compute.mul(middle, middle)
    middle = T.compute.mul(middle, src2)
    out = T.compute.add(middle, src3, shape=(M4, N4), dtype=dtype)
    T.copy(out, output)
