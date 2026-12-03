# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.

from core.frontend.dsl import T

def scatter_elements():
    """
    scatter_elements算子DSL实现
    """
    pass

@T.prim_func
def scatter_elements():
    T.compute.scalar_aiv()
