"""SelectScatter expansion: write src into the slice at (dim, index) of a copied self."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import output_dtype, output_shape
from .registry import register_expansion


def _kwarg_or_arg(node, names, arg_indices, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    for name in names:
        if name in kwargs:
            return kwargs[name]
    args = kwargs.get("_args") or []
    for idx in arg_indices:
        if len(args) > idx:
            return args[idx]
    return default


@register_expansion("select_scatter")
def expand_select_scatter(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Model ``out = self; out.select(dim, index) = src`` as an indexed write.

    The written region volume equals the src tensor volume; carry dim/index
    explicitly so the costmodel prices the write by written volume instead of
    the full output volume (CANN decomposes select_scatter to copy + strided
    write, no dedicated kernel).
    """
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    dim = _kwarg_or_arg(node, ("dim",), (0,), 0)
    index = _kwarg_or_arg(node, ("index",), (1,), 0)
    attrs = {
        "slice_mode": "select_scatter",
        "dim": dim,
        "index": index,
        "semantic": "out = self; out.select(dim, index) = src",
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }
    if len(inputs) >= 2:
        return [(TileOpCode.INDEX_PUT, output, [inputs[0], inputs[1]], attrs, MemLoc.GM)]
    return [(TileOpCode.INDEX_PUT, output, [inputs[0]], attrs, MemLoc.GM)]
