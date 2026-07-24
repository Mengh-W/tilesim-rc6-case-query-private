"""Softmax expansion: reduce_max + broadcast + sub + exp + reduce_sum + broadcast + div."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape, reduced_shape


@register_expansion("softmax")
def expand_softmax(node, inputs, output, dtype_expr, shape_expr) -> list:
    row_max = "softmax_row_max"
    row_max_bc = "softmax_row_max_bc"
    shifted = "softmax_shifted"
    exp = "softmax_exp"
    row_sum = "softmax_row_sum"
    row_sum_bc = "softmax_row_sum_bc"
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim", kwargs.get("axis", -1))
    if dim is None:
        dim = -1
    in_shape = input_shape(node, fallback=shape_expr)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    stat_shape = reduced_shape(in_shape, dim, keepdim=True)
    return [
        (TileOpCode.REDUCE_MAX, row_max, [inputs[0]], {"reduce_axis": dim, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_max_bc, [row_max], {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.SUB, shifted, [inputs[0], row_max_bc], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.EXP, exp, [shifted], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, row_sum, [exp], {"reduce_axis": dim, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_sum_bc, [row_sum], {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.DIV, output, [exp, row_sum_bc], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
