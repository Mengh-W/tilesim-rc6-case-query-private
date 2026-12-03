"""IndexAdd expansion: copy base tensor, scale source, then indexed accumulate."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


def _dim(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    if "dim" in kwargs:
        return kwargs["dim"]
    if "axis" in kwargs:
        return kwargs["axis"]
    args = kwargs.get("_args") or ()
    return args[0] if args else 0


def _alpha(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    if "alpha" in kwargs:
        return kwargs["alpha"]
    args = kwargs.get("_args") or ()
    return args[1] if len(args) > 1 else 1


@register_expansion("index_add")
@register_expansion("index_add_")
def expand_index_add(node, inputs, output, dtype_expr, shape_expr) -> list:
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    src_shape = input_shape(node, 2, fallback=out_shape)
    dim = _dim(node)
    alpha = _alpha(node)
    source = inputs[2]
    ops = [
        (TileOpCode.COPY, output, [inputs[0]],
         {"semantic": "initialize index_add output from self", "_output_shape": out_shape, "_output_dtype": out_dtype},
         MemLoc.GM),
    ]

    if len(inputs) > 3:
        scaled = "index_add_scaled_source"
        ops.append((TileOpCode.MUL, scaled, [source, inputs[3]],
                    {"semantic": "source * alpha tensor", "_output_shape": src_shape, "_output_dtype": out_dtype},
                    MemLoc.GM))
        source = scaled
    elif alpha not in (None, 1, 1.0):
        scaled = "index_add_scaled_source"
        ops.append((TileOpCode.MULS, scaled, [source],
                    {"scalar": alpha, "semantic": "source * alpha", "_output_shape": src_shape,
                     "_output_dtype": out_dtype}, MemLoc.GM))
        source = scaled

    ops.append((
        TileOpCode.INDEX_PUT,
        output,
        [output, source, inputs[1]],
        {
            "accumulate": True,
            "dim": dim,
            "scatter_mode": "index_add",
            "semantic": "self.index_add_(dim, index, source, alpha=alpha)",
            "_output_shape": out_shape,
            "_output_dtype": out_dtype,
        },
        MemLoc.GM,
    ))
    return ops
