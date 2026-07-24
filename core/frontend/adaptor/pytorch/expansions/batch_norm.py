"""BatchNorm expansion (inference mode): normalize + affine.

Decomposes: y = (x - mean) / sqrt(var + eps) * weight + bias

Roofline-focused: the dominant cost is spatial reduction + elementwise ops.
"""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape, reduced_shape


def _spatial_reduce_config(node):
    shape = input_shape(node, fallback=())
    if len(shape) <= 1:
        return None, math.prod(shape) if shape else 1, (1,) if shape else ()
    axes = tuple(i for i in range(len(shape)) if i != 1)
    denom = math.prod(shape[i] for i in axes) if axes else 1
    return axes, denom, reduced_shape(shape, axes, keepdim=True)


@register_expansion("batch_norm")
def expand_batch_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    reduce_axis, reduce_count, stat_shape = _spatial_reduce_config(node)
    in_shape = input_shape(node, fallback=shape_expr)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    ops = [
        # mean(x)
        (TileOpCode.REDUCE_SUM, "bn_sum", [inputs[0]], {"reduce_axis": reduce_axis, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.DIVS, "bn_mean", ["bn_sum"], {"scalar": reduce_count, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        # x - mean
        (TileOpCode.SUB, "bn_centered", [inputs[0], "bn_mean"], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        # var = mean((x - mean)^2)
        (TileOpCode.MUL, "bn_sq", ["bn_centered", "bn_centered"], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "bn_var_sum", ["bn_sq"], {"reduce_axis": reduce_axis, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.DIVS, "bn_var", ["bn_var_sum"], {"scalar": reduce_count, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        # rstd = 1 / sqrt(var + eps)
        (TileOpCode.ADDS, "bn_var_eps", ["bn_var"], {"scalar": 1e-5, "_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        (TileOpCode.RSQRT, "bn_rstd", ["bn_var_eps"], {"_output_shape": stat_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
        # normalize: x_hat = (x - mean) * rstd
        (TileOpCode.MUL, "bn_normed", ["bn_centered", "bn_rstd"], {"_output_shape": in_shape, "_output_dtype": dtype_expr}, MemLoc.GM),
    ]
    if len(inputs) > 1:
        weighted = output if len(inputs) <= 2 else "bn_weighted"
        weighted_dtype = out_dtype if weighted == output else dtype_expr
        ops.append((TileOpCode.MUL, weighted, ["bn_normed", inputs[1]], {"_output_shape": out_shape, "_output_dtype": weighted_dtype}, MemLoc.GM))
        if len(inputs) > 2:
            ops.append((TileOpCode.ADD, output, ["bn_weighted", inputs[2]], {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM))
    else:
        ops.append((TileOpCode.MULS, output, ["bn_normed"], {"scalar": 1, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM))
    return ops
