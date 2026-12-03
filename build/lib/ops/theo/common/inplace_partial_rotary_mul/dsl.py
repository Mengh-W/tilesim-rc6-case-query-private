# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

x_size, cos_sin_size, x_dtype, rope_dtype = T.define_symbol(4)

# InplacePartialRotaryMul 理论极限 DSL（移植自 master）。
# output = x*cos + rotate_interleaved(x)*sin；x/cos/sin 统一转 FP32 计算。
# rotate_interleaved 的 Gather 以一次同规模 VCOPY 代理；交替取反的 MULS
# 不显式建模（master 同款限制）。


@T.prim_func
def inplace_partial_rotary_mul(x: T.Tensor((x_size,), x_dtype),
                               cos: T.Tensor((cos_sin_size,), rope_dtype),
                               sin: T.Tensor((cos_sin_size,), rope_dtype),
                               out: T.Tensor((x_size,), x_dtype)):
    x_fp32 = T.compute.cast(x, shape=(x_size,), dtype=DType.FP32)
    cos_fp32 = T.compute.cast(cos, shape=(cos_sin_size,), dtype=DType.FP32)
    sin_fp32 = T.compute.cast(sin, shape=(cos_sin_size,), dtype=DType.FP32)

    # rotate_interleaved 的 Gather 以 UB->UB VCOPY 代理
    rotated = T.compute.view(x_fp32, shape=(x_size,), dtype=DType.FP32)
    T.copy(x_fp32, rotated)

    term1 = T.compute.mul(x_fp32, cos_fp32)
    term2 = T.compute.mul(rotated, sin_fp32)
    output_fp32 = T.compute.add(term1, term2)
    output_ub = T.compute.cast(output_fp32, shape=(x_size,), dtype=x_dtype)
    T.copy(output_ub, out)
