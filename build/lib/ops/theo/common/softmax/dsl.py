# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

M, N = 1024, 1024

dtype = DType.FP32

mem_loc = MemLoc.GM

@T.prim_func
def softmax(src: T.Tensor((M, N), dtype),
               dst: T.Tensor((M, N), dtype)):
    temp_tensor = T.compute.mul(src, src)
    reduce_n = T.compute.reduce_max(temp_tensor, axis=1, shape=(M, 1), dtype=dtype)
    reduce_brcb = T.compute.broadcast(reduce_n, axis=1, shape=(M, N), dtype=dtype)
    temp_tensor = T.compute.sub(temp_tensor, reduce_brcb)
    temp_tensor = T.compute.exp(temp_tensor, shape=(M, N), dtype=dtype)
    reduce_n = T.compute.reduce_sum(temp_tensor, axis=1, shape=(M, 1), dtype=dtype)
    reduce_brcb = T.compute.broadcast(reduce_n, axis=1, shape=(M, N), dtype=dtype)
    temp_tensor = T.compute.div(temp_tensor, reduce_brcb)
    T.copy(temp_tensor, dst)
