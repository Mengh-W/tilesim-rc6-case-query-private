"""Rsqrt expansion: 1 / sqrt(x), modeled as VSQRT + VDIVS."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("rsqrt")
def expand_rsqrt(node, inputs, output, dtype_expr, shape_expr) -> list:
    sqrt_name = "rsqrt_sqrt"
    return [
        (TileOpCode.SQRT, sqrt_name, [inputs[0]], {}, MemLoc.GM),
        (TileOpCode.DIVS, output, [sqrt_name], {"scalar": 1}, MemLoc.GM),
    ]
