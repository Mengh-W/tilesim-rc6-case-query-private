"""Clamp expansion: MINS(x, max) -> MAXS(result, min)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("clamp")
def expand_clamp(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MINS, "clamp_max", [inputs[0]], {}, MemLoc.GM),
        (TileOpCode.MAXS, output, ["clamp_max"], {}, MemLoc.GM),
    ]
