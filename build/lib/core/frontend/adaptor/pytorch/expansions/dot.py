"""Dot product expansion: sum(input * other)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("dot")
def expand_dot(node, inputs, output, dtype_expr, shape_expr) -> list:
    prod = "dot_prod"
    return [
        (TileOpCode.MUL, prod, [inputs[0], inputs[1]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, output, [prod], {"reduce_axis": None}, MemLoc.GM),
    ]
