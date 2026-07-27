"""Scatter expansion as copy plus indexed update."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import output_dtype, output_shape
from .registry import register_expansion


def _arg_or_kwarg(node, names, arg_indices, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    for name in names:
        if name in kwargs:
            return kwargs[name]
    args = kwargs.get("_args") or []
    for idx in arg_indices:
        if len(args) > idx:
            return args[idx]
    return default


def _reduction_name(reduce):
    if reduce in (None, 0, "none", "replace"):
        return "none"
    if reduce in (1, "add", "sum"):
        return "add"
    if reduce in (2, "mul", "multiply"):
        return "mul"
    if reduce in (3, "max", "amax"):
        return "max"
    if reduce in (4, "min", "amin"):
        return "min"
    if reduce in (5, "mean"):
        return "mean"
    return "none"


def _expand_scatter_common(node, inputs, output, dtype_expr, shape_expr, reduce_default=0) -> list:
    if len(inputs) < 3:
        raise ValueError("scatter expects self, index, and src tensors")

    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    dim = _arg_or_kwarg(node, ("dim", "axis"), (1, 0), 0)
    reduce = _arg_or_kwarg(node, ("reduce", "reduction"), (4, 1), reduce_default)
    reduction = _reduction_name(reduce)
    index = inputs[1]
    src = inputs[2]

    attrs = {
        "dim": dim,
        "reduce": reduce,
        "reduction": reduction,
        "accumulate": reduction == "add",
        "scatter_mode": "scatter",
        "semantic": "out = self; out.scatter_(dim, index, src, reduce)",
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    ops = []
    target = output
    if output != inputs[0]:
        ops.append((TileOpCode.COPY, output, [inputs[0]],
                    {"semantic": "initialize scatter output from self",
                     "_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM))
    ops.append((TileOpCode.INDEX_PUT, target, [target, src, index], attrs, MemLoc.GM))
    return ops


@register_expansion("scatter")
@register_expansion("scatter_")
def expand_scatter(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate aclnnScatter/torch.scatter as indexed writes into a copied self tensor."""
    return _expand_scatter_common(node, inputs, output, dtype_expr, shape_expr, reduce_default=0)


@register_expansion("scatter_add")
@register_expansion("scatter_add_")
def expand_scatter_add(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate aclnnScatterAdd/torch.scatter_add as indexed accumulation into self."""
    return _expand_scatter_common(node, inputs, output, dtype_expr, shape_expr, reduce_default=1)
