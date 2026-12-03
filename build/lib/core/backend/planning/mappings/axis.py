"""提供 axis 相关实现。"""
from dataclasses import dataclass

from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.backend.planning.mappings.registry import register_mapping


@dataclass(frozen=True)
@register_mapping("axis")
class AxisMapping:
    """处理 `AxisMapping` 的职责。"""

    cv_group_dim: int | str = 0
    lane_dim: int | str = -1
    name: str = "axis"

    def __call__(self, ctx: MappingContext) -> CoreBinding:
        """实现对应的 Python 协议。"""
        cv_index = ctx.index[self._position(self.cv_group_dim, ctx)] if ctx.index else 0
        if ctx.core_type != "AIV":
            return CoreBinding(cv_group=int(cv_index) % max(1, ctx.cv_group_num))
        lane_index = ctx.index[self._position(self.lane_dim, ctx)] if ctx.index else 0
        return CoreBinding(
            cv_group=int(cv_index) % max(1, ctx.cv_group_num),
            lane=int(lane_index) % max(1, ctx.aiv_lanes_per_group),
        )

    @staticmethod
    def _position(dim: int | str, ctx: MappingContext) -> int:
        """处理 `_position` 的职责。"""
        if isinstance(dim, str):
            if dim not in ctx.index_names:
                raise ValueError(f"unknown mapping axis: {dim}")
            return ctx.index_names.index(dim)
        position = int(dim)
        if position < 0:
            position += len(ctx.index)
        if position < 0 or position >= len(ctx.index):
            raise ValueError(f"mapping axis {dim} is out of range")
        return position
