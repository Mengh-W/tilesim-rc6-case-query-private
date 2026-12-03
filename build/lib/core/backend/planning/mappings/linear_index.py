"""提供 linear_index 相关实现。"""
from dataclasses import dataclass

from core.backend.planning.core_mapping import CoreBinding, MappingContext, binding_from_core_id
from core.backend.planning.mappings.registry import register_mapping


@dataclass(frozen=True)
@register_mapping("linear_index")
class LinearIndexMapping:
    """处理 `LinearIndexMapping` 的职责。"""

    index_order: tuple[str, ...] | None = None
    name: str = "linear_index"

    def __call__(self, ctx: MappingContext) -> CoreBinding:
        """实现对应的 Python 协议。"""
        return binding_from_core_id(ctx, _linearize(ctx, self.index_order))


def _linearize(ctx: MappingContext, index_order: tuple[str, ...] | None) -> int:
    """处理 `_linearize` 的职责。"""
    if not ctx.index:
        return 0
    positions = {name: pos for pos, name in enumerate(ctx.index_names)}
    ordered = [positions[name] for name in index_order or () if name in positions]
    ordered.extend(pos for pos in range(len(ctx.index)) if pos not in ordered)
    linear = 0
    for pos in ordered:
        extent = int(ctx.ranges[pos]) if pos < len(ctx.ranges) else 1
        linear = linear * max(1, extent) + int(ctx.index[pos])
    return linear
