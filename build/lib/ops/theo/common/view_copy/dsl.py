# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from core.frontend.dsl import T

DEST_SIZE, SRC_SIZE, dtype = T.define_symbol(3)

@T.prim_func
def view_copy(dest: T.Tensor((DEST_SIZE,), dtype),
                 src: T.Tensor((SRC_SIZE,), dtype)):
    dest_ub = T.compute.view(dest, shape=(DEST_SIZE,), dtype=dtype)
    src_ub = T.compute.view(src, shape=(SRC_SIZE,), dtype=dtype)
    T.copy(src_ub, dest_ub)
    T.copy(dest_ub, dest)
