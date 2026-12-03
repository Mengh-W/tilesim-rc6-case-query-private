# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType, MemLoc

dtype = DType.FP32

mem_loc = MemLoc.GM

a = 128 * 128

b = 128 * 128

c = 128 * 128

@T.prim_func
def tile_min(src1: T.Tensor((a,), dtype),
                src2: T.Tensor((b,), dtype),
                dst: T.Tensor((c,), dtype)):
    src1_brcb = T.compute.broadcast(src1, axis=0, shape=(c,), dtype=dtype)
    src2_brcb = T.compute.broadcast(src2, axis=0, shape=(c,), dtype=dtype)
    dst_ub = T.compute.min(src1_brcb, src2_brcb)
    T.copy(dst_ub, dst)
