# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

a = 128 * 128

b = 128 * 128

dtype = DType.FP32

out_dtype = DType.INT8

@T.prim_func
def theo_greater_equal(src1: T.Tensor((a,), dtype),
                          output: T.Tensor((b,), out_dtype)):
    cmp_out = T.compute.greater_equal(src1, src1, shape=(a,), dtype=dtype)
    sel_out = T.compute.select(cmp_out, src1, shape=(a,), dtype=dtype)
    conv_out = T.compute.cast(sel_out, shape=(b,), dtype=out_dtype)
    T.copy(conv_out, output)
