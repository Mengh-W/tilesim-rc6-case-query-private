"""Norm (L2) expansion: sqrt(sum(x * x))."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


@register_expansion("norm")
def expand_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    in_shape = input_shape(node, fallback=shape_expr)
    out_shape = output_shape(node, fallback=())
    out_dtype = output_dtype(node, fallback=dtype_expr)
    return [
        (TileOpCode.MUL, "norm_sq", [inputs[0], inputs[0]], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "norm_sum", ["norm_sq"], {"reduce_axis": None, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.SQRT, output, ["norm_sum"], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
