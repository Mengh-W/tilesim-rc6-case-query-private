"""Reciprocal latency approximation.

tilesim currently has DIVS for tensor/scalar but no scalar/tensor TileOp.
Use one VEC scalar-divide-class instruction to account for roofline cost only;
this expansion is not a numerically reusable implementation of 1/x.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("reciprocal")
def expand_reciprocal(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.DIVS, output, [inputs[0]], {"scalar": 1}, MemLoc.GM),
    ]
