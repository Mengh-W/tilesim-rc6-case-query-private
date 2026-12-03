"""ATen ones tensor factory expansion."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("ones")
def expand_ones(node, inputs, output, dtype_expr, shape_expr) -> list:
    if inputs:
        raise ValueError("aten.ones is a tensor factory and must not have tensor inputs")
    return [(
        TileOpCode.VEC_DUP,
        output,
        [],
        {
            "scalar": 1,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]


@register_expansion("ones_like")
def expand_ones_like(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) != 1:
        raise ValueError("aten.ones_like requires one tensor input")
    return [(
        TileOpCode.VEC_DUP,
        output,
        [],
        {
            "scalar": 1,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]


@register_expansion("zeros")
def expand_zeros(node, inputs, output, dtype_expr, shape_expr) -> list:
    if inputs:
        raise ValueError("aten.zeros is a tensor factory and must not have tensor inputs")
    return [(
        TileOpCode.VEC_DUP,
        output,
        [],
        {
            "scalar": 0,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]


@register_expansion("zeros_like")
def expand_zeros_like(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) != 1:
        raise ValueError("aten.zeros_like requires one tensor input")
    return [(
        TileOpCode.VEC_DUP,
        output,
        [],
        {
            "scalar": 0,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]
