# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

batch, M1, K1, B2, K2, N2, B3, M3, N3 = 1, 128, 128, 1, 128, 128, 1, 128, 128

input_d_type = DType.FP32

output_d_type = DType.FP32

@T.prim_func
def batch_matmul(src1: T.Tensor((M1, K1), input_d_type),
                    src2: T.Tensor((K2, N2), input_d_type),
                    output: T.Tensor((M3, N3), output_d_type)):
    for _ in T.serial(batch):
        output_l0c = T.compute.gemm(src1, src2, shape=(M3, N3), dtype=output_d_type)
    T.copy(output_l0c, output)
