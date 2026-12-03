# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

ROW, DIM, input_dtype = T.define_symbol(3)

# vllm-ascend 的 triton_q_rms 理论极限 DSL（移植自 master）。
# variance = sum(x*x, axis=-1) / dim；output = x * rsqrt(variance + eps)。
# FP16/BF16 输入转 FP32 计算再转回；FP32 的首尾 cast 后端视为无操作。
# /DIM 与 +eps 分别以同规模 MULS/ADD 代理标量指令吞吐（数值不参与理论计费）。


@T.prim_func
def triton_rms_kernel(x: T.Tensor((ROW, DIM), input_dtype),
                      output: T.Tensor((ROW, DIM), input_dtype)):
    x_fp32 = T.compute.cast(x, shape=(ROW, DIM), dtype=DType.FP32)
    square_fp32 = T.compute.mul(x_fp32, x_fp32)
    sum_fp32 = T.compute.reduce_sum(square_fp32, axis=1, shape=(ROW, 1), dtype=DType.FP32,
                                    independent_reductions=True)
    # 同规模 MUL/ADD 代理 MULS(1/DIM) 与 ADDS(eps)，避免标量 GM 搬运（master 同款技巧）
    mean_fp32 = T.compute.mul(sum_fp32, sum_fp32)
    eps_fp32 = T.compute.add(mean_fp32, mean_fp32)
    rstd_fp32 = T.compute.sqrt(eps_fp32, shape=(ROW, 1), dtype=DType.FP32)
    rstd_bc = T.compute.broadcast(rstd_fp32, axis=1, shape=(ROW, DIM), dtype=DType.FP32)
    normalized = T.compute.mul(x_fp32, rstd_bc)
    output_ub = T.compute.cast(normalized, shape=(ROW, DIM), dtype=input_dtype)
    T.copy(output_ub, output)
