"""Std expansion: E[x^2] - (E[x])^2 then sqrt.

CANN aclnnStd -> reduce_std_v2（arch35/A5，MIX_AIV_1_0，复用 reduce_var 调度）：
var 归约 + sqrt。本 expansion 按 var 链 + SQRT 建模；correction（unbiased）
只影响数值除数，不影响成本。
"""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import output_dtype, output_shape


def _as_dims(dim, rank):
    if dim is None:
        return list(range(rank))
    if isinstance(dim, int):
        dims = [dim]
    else:
        dims = list(dim)
    return [d + rank if d < 0 else d for d in dims]


@register_expansion("std")
def expand_std(node, inputs, output, dtype_expr, shape_expr) -> list:
    input_shape = node.input_shapes[0] if node.input_shapes else node.output_shapes[0]
    rank = len(input_shape)
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim", kwargs.get("axis"))
    dims = _as_dims(dim, rank)
    reduce_count = math.prod(input_shape[d] for d in dims) if dims else math.prod(input_shape)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)

    attrs = {"reduce_axis": dim, "_output_shape": out_shape, "_output_dtype": out_dtype}
    return [
        (TileOpCode.MUL, "std_sq", [inputs[0], inputs[0]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "std_sum_sq", ["std_sq"], dict(attrs), MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "std_sum", [inputs[0]], dict(attrs), MemLoc.GM),
        (TileOpCode.DIVS, "std_mean_sq", ["std_sum_sq"], {**attrs, "scalar": reduce_count}, MemLoc.GM),
        (TileOpCode.DIVS, "std_mean", ["std_sum"], {**attrs, "scalar": reduce_count}, MemLoc.GM),
        (TileOpCode.MUL, "std_mean2", ["std_mean", "std_mean"], dict(attrs), MemLoc.GM),
        (TileOpCode.SUB, "std_var", ["std_mean_sq", "std_mean2"], dict(attrs), MemLoc.GM),
        (TileOpCode.SQRT, output, ["std_var"], dict(attrs), MemLoc.GM),
    ]
