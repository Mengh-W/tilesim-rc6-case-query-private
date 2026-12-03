# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.

from core.frontend.dsl import T

def floor_div():
    """
    floor_div算子DSL实现
    """
    pass

@T.prim_func
def floor_div():
    T.compute.scalar_aiv()
