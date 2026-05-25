"""Norm (L2) expansion: sqrt(sum(x * x))."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("norm")
def expand_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MUL, "norm_sq", [inputs[0], inputs[0]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "norm_sum", ["norm_sq"], {}, MemLoc.GM),
        (TileOpCode.SQRT, output, ["norm_sum"], {}, MemLoc.GM),
    ]
