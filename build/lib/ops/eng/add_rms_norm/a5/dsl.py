# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""AddRmsNorm DSL exports, organized by NORMAL and SPLIT_D algorithms.

Legacy dtype aliases below remain compatible with existing callers. The
operator selects bounded specializations using its dtype/tiling guards.
"""

from .normal import addrmsnorm_normal, addrmsnorm_normal_fp16
from .split_d import (
    addrmsnorm_split_d,
    addrmsnorm_split_d_fp16_12288,
    addrmsnorm_split_d_fp16_wide,
)

addrmsnorm_a5_normal_b16 = addrmsnorm_normal
addrmsnorm_a5_normal_fp32 = addrmsnorm_normal
addrmsnorm_a5_split_d_b16 = addrmsnorm_split_d
addrmsnorm_a5_split_d_fp32 = addrmsnorm_split_d
