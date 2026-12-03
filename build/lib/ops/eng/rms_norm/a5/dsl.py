# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""RmsNorm DSL exports, organized by NORMAL and SPLIT_D algorithms.

Legacy dtype aliases below remain compatible with existing callers. The
operator selects bounded specializations using its dtype/tiling guards.
"""
from .normal import rmsnorm_normal, rmsnorm_normal_bf16_fp32_gamma
from .split_d import rmsnorm_split_d, rmsnorm_split_d_bf16_fp32_gamma

rms_norm_normal_fp32 = rmsnorm_normal
rms_norm_normal_fp16 = rmsnorm_normal
rms_norm_normal_bf16 = rmsnorm_normal
rms_norm_split_fp32 = rmsnorm_split_d
rms_norm_split_fp16 = rmsnorm_split_d
rms_norm_split_bf16 = rmsnorm_split_d
