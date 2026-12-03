"""Clone/copy expansion as explicit data movement."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("clone")
def expand_clone(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        return []
    ub_name = f"_ub_{output}"
    return [
        (TileOpCode.COPY, ub_name, [inputs[0]], {"_output_shape": shape_expr}, MemLoc.UB),
        (TileOpCode.COPY, output, [ub_name], {"_output_shape": shape_expr}, MemLoc.GM),
    ]
