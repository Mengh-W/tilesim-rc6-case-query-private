# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Order ready tasks by their outer iteration, then pipeline stage."""
from dataclasses import dataclass, field

from core.backend.planning.subtask_graph import SubTask
from core.backend.planning.policies.registry import register_policy


@register_policy("wavefront")
@dataclass
class WavefrontPolicy:
    """Finish earlier outer iterations before filling bounded pipes with later ones.

    Operators opt in when their first task index identifies a pipeline wave.
    Channel readiness and core binding remain the planner's responsibility.
    """

    task_priority: dict[str, int] = field(default_factory=dict)

    def choose(self, ready: list[SubTask]) -> SubTask:
        return min(ready, key=lambda st: (
            st.index[0] if st.index else 0,
            self.task_priority.get(st.task_name, 0), st.task_name, st.index,
        ))
