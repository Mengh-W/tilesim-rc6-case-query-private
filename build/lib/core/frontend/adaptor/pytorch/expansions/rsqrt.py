"""Rsqrt expansion using the native RSQRT TileOp."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("rsqrt")
def expand_rsqrt(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.RSQRT, output, [inputs[0]], {}, MemLoc.GM),
    ]
