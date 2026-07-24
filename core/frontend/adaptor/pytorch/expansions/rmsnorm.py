"""RMSNorm expansion: x / sqrt(mean(x^2)) = x / sqrt(sum(x^2) / n)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape, reduced_shape


@register_expansion("rmsnorm")
def expand_rms_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    pow_name = "rmsnorm_pow"
    sum_name = "rmsnorm_sum"
    mean_name = "rmsnorm_mean"
    sqrt_name = "rmsnorm_sqrt"
    in_shape = input_shape(node, fallback=shape_expr)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    stat_shape = reduced_shape(in_shape, -1, keepdim=True)
    n = shape_expr[-1]  # reduce axis dimension size
    return [
        (TileOpCode.MUL, pow_name, [inputs[0], inputs[0]], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, sum_name, [pow_name], {"reduce_axis": -1, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.DIVS, mean_name, [sum_name], {"scalar": n, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.SQRT, sqrt_name, [mean_name], {"_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.DIV, output, [inputs[0], sqrt_name], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
