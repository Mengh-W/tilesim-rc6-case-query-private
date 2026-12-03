"""提供 round_robin 相关实现。"""
from dataclasses import dataclass

from core.backend.planning.core_mapping import CoreBinding, MappingContext, binding_from_core_id
from core.backend.planning.mappings.registry import register_mapping


@dataclass(frozen=True)
@register_mapping("round_robin")
class RoundRobinMapping:
    """处理 `RoundRobinMapping` 的职责。"""

    name: str = "round_robin"

    def __call__(self, ctx: MappingContext) -> CoreBinding:
        """实现对应的 Python 协议。"""
        return binding_from_core_id(ctx, ctx.ordinal)
