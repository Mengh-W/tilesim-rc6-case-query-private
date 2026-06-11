"""Reciprocal expansion: 1/x modeled as one VEC division."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("reciprocal")
def expand_reciprocal(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.DIVS, output, [inputs[0]], {"scalar": 1}, MemLoc.GM),
    ]
