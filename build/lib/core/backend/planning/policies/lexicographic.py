"""提供 lexicographic 相关实现。"""
from dataclasses import dataclass, field

from core.backend.planning.subtask_graph import SubTask
from core.backend.planning.policies.registry import register_policy


@register_policy("lexicographic")
@dataclass
class LexicographicPolicy:
    """处理 `LexicographicPolicy` 的职责。"""
    task_priority: dict[str, int] = field(default_factory=dict)

    def choose(self, ready: list[SubTask]) -> SubTask:
        """处理 `choose` 的职责。"""
        return min(ready, key=lambda st: (self.task_priority.get(st.task_name, 0), st.task_name, st.index))
