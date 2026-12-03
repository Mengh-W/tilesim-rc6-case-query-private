# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T
from core.common import DType

UPDATE_SIZE, TOTAL_SIZE, dtype = T.define_symbol(3)

@T.prim_func
def scatter_nd_update(input_x: T.Tensor((TOTAL_SIZE,), dtype),
                         indices: T.Tensor((1,), DType.INT32),
                         updates: T.Tensor((UPDATE_SIZE,), dtype),
                         output: T.Tensor((TOTAL_SIZE,), dtype)):
    updates_ub = T.compute.view(updates, shape=(UPDATE_SIZE,), dtype=dtype)
    input_ub = T.compute.view(input_x, shape=(TOTAL_SIZE,), dtype=dtype)
    merged = T.compute.add(input_ub, updates_ub, shape=(TOTAL_SIZE,), dtype=dtype)
    T.copy(merged, output)
