"""Var expansion: E[x^2] - (E[x])^2."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


@register_expansion("var")
def expand_var(node, inputs, output, dtype_expr, shape_expr) -> list:
    in_shape = input_shape(node, fallback=shape_expr)
    out_shape = output_shape(node, fallback=())
    out_dtype = output_dtype(node, fallback=dtype_expr)
    return [
        (TileOpCode.MUL, "var_sq", [inputs[0], inputs[0]], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "var_sum_sq", ["var_sq"], {"reduce_axis": None, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "var_sum", [inputs[0]], {"reduce_axis": None, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, "var_mean_sq", ["var_sum_sq"], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, "var_mean", ["var_sum"], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "var_mean2", ["var_mean", "var_mean"], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.SUB, output, ["var_mean_sq", "var_mean2"], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
