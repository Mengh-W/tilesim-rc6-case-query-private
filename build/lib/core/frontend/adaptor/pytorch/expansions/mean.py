"""Mean expansion: reduce_sum followed by scalar division."""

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


@register_expansion("mean")
def expand_mean(node, inputs, output, dtype_expr, shape_expr) -> list:
    input_shape = node.input_shapes[0] if node.input_shapes else node.output_shapes[0]
    rank = len(input_shape)
    dim = node.kwargs.get("dim", node.kwargs.get("axis"))
    dims = _as_dims(dim, rank)
    reduce_count = math.prod(input_shape[d] for d in dims) if dims else math.prod(input_shape)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    return [
        (TileOpCode.REDUCE_SUM, "mean_sum", [inputs[0]], {"reduce_axis": dim, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, output, ["mean_sum"], {"scalar": reduce_count, "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM),
    ]
