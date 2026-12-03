"""提供 swizzle_2d 相关实现。"""
from dataclasses import dataclass

from core.backend.planning.core_mapping import CoreBinding, MappingContext, binding_from_core_id
from core.backend.planning.mappings.registry import register_mapping
from core.backend.planning.mappings.linear_index import _linearize


@dataclass(frozen=True)
@register_mapping("swizzle_2d")
class Swizzle2DMapping:
    """处理 `Swizzle2DMapping` 的职责。"""

    panel: int = 1
    direction: str = "row"
    name: str = "swizzle_2d"

    def __call__(self, ctx: MappingContext) -> CoreBinding:
        """实现对应的 Python 协议。"""
        if len(ctx.index) < 2 or len(ctx.ranges) < 2:
            return binding_from_core_id(ctx, _linearize(ctx, None))
        i, j = int(ctx.index[0]), int(ctx.index[1])
        m_tiles, n_tiles = int(ctx.ranges[0]), int(ctx.ranges[1])
        panel = max(1, int(self.panel))
        if self.direction.lower() == "col":
            panel_id, in_panel = j // panel, j % panel
            linear_id = panel_id * (m_tiles * panel) + i * panel + in_panel
        else:
            panel_id, in_panel = i // panel, i % panel
            linear_id = panel_id * (panel * n_tiles) + j * panel + in_panel
        return binding_from_core_id(ctx, linear_id)
