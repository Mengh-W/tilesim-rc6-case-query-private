"""Negation expansion: x * -1."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("neg")
def expand_neg(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MULS, output, [inputs[0]], {"scalar": -1}, MemLoc.GM),
    ]
