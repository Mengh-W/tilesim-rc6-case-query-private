# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

m1, n1, m2, n2, dtype, out_dtype = [128, 128, 128, 128, DType.FP32, DType.INT8]

@T.prim_func
def theo_equal(src1: T.Tensor((m1, n1), dtype),
                  output: T.Tensor((m2, n2), out_dtype)):
    cmp_out = T.compute.equal(src1, src1, shape=(m1, n1), dtype=dtype)
    sel_out = T.compute.select(cmp_out, src1, shape=(m1, n1), dtype=dtype)
    conv_out = T.compute.cast(sel_out, shape=(m2, n2), dtype=out_dtype)
    T.copy(conv_out, output)
