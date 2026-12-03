# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供 sequence 相关实现。"""
from __future__ import annotations

from typing import Optional

import numpy as np


def generate_sequence_lengths_truncated(
    num_sequences: int,
    mean: float,
    std: float,
    min_length: int = 1,
    max_length: int | None = None,
    seed: Optional[int] = 1,
) -> list[int]:
    """处理 `generate_sequence_lengths_truncated` 的职责。"""

    from scipy.stats import truncnorm

    if seed is not None:
        np.random.seed(seed)

    if max_length is None:
        max_length = int(mean + 6 * std)

    a = (min_length - mean) / std
    b = (max_length - mean) / std
    lengths = truncnorm.rvs(a, b, loc=mean, scale=std, size=num_sequences)
    return np.clip(np.round(lengths).astype(int), min_length, max_length).tolist()
