# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.

from core.frontend.dsl import T

def sparse_attn_sharedkv_metadata():
    """
    sparse_attn_sharedkv_metadata算子DSL实现
    """
    pass

@T.prim_func
def sparse_attn_sharedkv_metadata():
    T.compute.scalar_aiv()
