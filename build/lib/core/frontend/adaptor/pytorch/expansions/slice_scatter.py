"""SliceScatter expansion: slice write into self, priced by written (value) volume."""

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


@register_expansion("slice_scatter")
def expand_slice_scatter(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Model ``x[dim, start:end:step] = value`` as an indexed write into self.

    The written region volume equals the value tensor volume; carry the slice
    attrs explicitly so the costmodel prices the write by written volume instead
    of the full output volume (CANN SliceWrite writes only the slice region).
    """
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    dim = _kwarg_or_arg(node, ("dim",), (2,), 0)
    start = _kwarg_or_arg(node, ("start",), (3,), 0)
    end = _kwarg_or_arg(node, ("end",), (4,), None)
    step = _kwarg_or_arg(node, ("step",), (5,), 1)
    attrs = {
        "slice_mode": "slice_scatter",
        "dim": dim,
        "start": start,
        "end": end,
        "step": step,
        "semantic": "out = self; out[dim, start:end:step] = value",
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }
    if len(inputs) >= 2:
        return [(TileOpCode.INDEX_PUT, output, [inputs[0], inputs[1]], attrs, MemLoc.GM)]
    return [(TileOpCode.INDEX_PUT, output, [inputs[0]], attrs, MemLoc.GM)]
