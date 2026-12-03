# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

TOK, HC, D, HC_D, dtype = T.define_symbol(5)

@T.prim_func
def hc_pre_invrms(x: T.Tensor((TOK, HC, D), dtype),
                     inv_rms_out: T.Tensor((TOK, 1), dtype)):
    x_2d = T.compute.view(x, shape=(TOK, HC_D), dtype=dtype)
    x_fp32 = T.compute.cast(x_2d, shape=(TOK, HC_D), dtype=DType.FP32)
    x_fp32 = T.compute.mul(x_fp32, x_fp32)
    x_rms_reduce = T.compute.reduce_sum(x_fp32, axis=-1, shape=(TOK, 1), dtype=DType.FP32)
    x_rms_reduce = T.compute.muls(x_rms_reduce, 1.0)
    x_rms_reduce = T.compute.add(x_rms_reduce, x_rms_reduce)
    x_rms_reduce = T.compute.sqrt(x_rms_reduce, shape=(TOK, 1), dtype=DType.FP32)
    x_rms_reduce = T.compute.div(x_rms_reduce, x_rms_reduce)
    out = T.compute.cast(x_rms_reduce, shape=(TOK, 1), dtype=dtype)
    T.copy(out, inv_rms_out)
