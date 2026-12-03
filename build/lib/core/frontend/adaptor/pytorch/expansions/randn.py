"""ATen standard-normal tensor factory expansion."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("randn")
def expand_randn(node, inputs, output, dtype_expr, shape_expr) -> list:
    if inputs:
        raise ValueError("aten.randn is a tensor factory and must not have tensor inputs")
    return [(
        TileOpCode.RANDOM_NORMAL,
        output,
        [],
        {
            "distribution": "normal",
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]
