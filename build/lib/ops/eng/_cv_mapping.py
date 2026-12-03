# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from __future__ import annotations

from core.backend.planning import CoreBinding, MappingContext


def same_first_index_cv_group(ctx: MappingContext) -> CoreBinding:
    """Bind pipeline stages with the same first task index to the same CV group."""

    first_index = int(ctx.index[0]) if ctx.index else 0
    cv_group = first_index % max(1, int(ctx.cv_group_num or 1))
    if ctx.core_type == "AIV":
        return CoreBinding(cv_group=cv_group, lane=0)
    return CoreBinding(cv_group=cv_group)


same_first_index_cv_group.__name__ = "same_first_index_cv_group"
