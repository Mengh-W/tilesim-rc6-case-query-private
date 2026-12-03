# Copyright (c) Huawei Technologies Co., Ltd. 2026. All rights reserved.
"""Comparison metrics for independently executing AIV lanes.

Resource work totals remain additive. Comparison time is the largest per-lane
component total across the evaluated CV groups; it is not a kernel makespan.
"""
from __future__ import annotations

from collections import defaultdict


AIV_COMPONENT_UNITS = {
    "vec": "aiv_vec", "aiv_vec": "aiv_vec", "aiv_scalar": "aiv_scalar",
    "aiv_mte2": "aiv_mte2", "aiv_mte3": "aiv_mte3",
}


def summarize_aiv_lanes(pipe_utilization: list[dict]) -> dict:
    """Sum work within each lane, then take the maximum across parallel lanes.

    Unknown lanes are reported separately, never treated as a third parallel
    lane or silently assigned to lane 0. The reported maximum then covers only
    identified lanes, and affected components are explicitly incomplete.
    """
    names = tuple(dict.fromkeys(AIV_COMPONENT_UNITS.values()))
    raw = dict.fromkeys(names, 0.0)
    unassigned = dict.fromkeys(names, 0.0)
    lanes = defaultdict(lambda: dict.fromkeys(names, 0.0))
    for row in pipe_utilization:
        if row.get("core_type") != "AIV":
            continue
        lane = row.get("lane")
        key = (row.get("cv_group"), lane)
        for unit, value in (row.get("pipe_busy_us") or {}).items():
            name = AIV_COMPONENT_UNITS.get(unit)
            if name is None:
                continue
            duration = float(value)
            raw[name] += duration
            if lane is None:
                unassigned[name] += duration
            else:
                lanes[key][name] += duration
    maximum = {name: max((values[name] for values in lanes.values()), default=0.0)
               for name in names}
    incomplete = [name for name in names if unassigned[name] != 0.0]
    return {
        "policy": "max_parallel_aiv_lanes",
        "scope": "evaluated_cv_groups",
        "lane_max_us": maximum,
        "raw_sum_us": raw,
        "unassigned_us": unassigned,
        "incomplete_components": incomplete,
        "complete": not incomplete,
        "lanes": [{"cv_group": group, "lane": lane, "component_us": values}
                  for (group, lane), values in sorted(
                      lanes.items(), key=lambda item: (str(item[0][0]), item[0][1]))],
    }
