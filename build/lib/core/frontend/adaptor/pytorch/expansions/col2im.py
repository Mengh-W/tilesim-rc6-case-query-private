"""Col2im expansion as zero-initialize plus sliding-window scatter-add."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


def _pair(node, names, arg_index: int, default):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = None
    for name in names:
        if name in kwargs:
            value = kwargs[name]
            break
    if value is None:
        args = kwargs.get("_args") or []
        if len(args) > arg_index:
            value = args[arg_index]
    if value is None:
        value = default
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return (int(value[0]), int(value[0]))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"col2im expects scalar or 2-value attr, got {value!r}")


def _infer_output_shape(in_shape, output_size, kernel_size):
    if in_shape is None:
        return None
    rank = len(in_shape)
    if rank not in (2, 3):
        raise ValueError(f"col2im expects 2D or 3D input, got rank {rank}")
    kh, kw = kernel_size
    channels_times_kernel = in_shape[0] if rank == 2 else in_shape[1]
    kernel_elems = kh * kw
    if kernel_elems <= 0 or channels_times_kernel % kernel_elems != 0:
        raise ValueError("col2im input channel dimension must be divisible by kernel_size product")
    channels = channels_times_kernel // kernel_elems
    out_h, out_w = output_size
    if rank == 2:
        return (channels, out_h, out_w)
    return (in_shape[0], channels, out_h, out_w)


@register_expansion("col2im")
def expand_col2im(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("col2im expects an input tensor")

    output_size = _pair(node, ("output_size", "inputSize"), 0, default=(1, 1))
    kernel_size = _pair(node, ("kernel_size", "kernelSize"), 1, default=(1, 1))
    dilation = _pair(node, ("dilation",), 2, default=(1, 1))
    padding = _pair(node, ("padding",), 3, default=(0, 0))
    stride = _pair(node, ("stride",), 4, default=(1, 1))
    in_shape = input_shape(node, fallback=None)
    out_shape = output_shape(
        node,
        fallback=shape_expr if shape_expr is not None else _infer_output_shape(in_shape, output_size, kernel_size),
    )
    out_dtype = output_dtype(node, fallback=dtype_expr)
    zero = f"{output}_zero"

    return [
        (
            TileOpCode.VEC_DUP,
            zero,
            [],
            {"scalar": 0.0, "_output_shape": out_shape, "_output_dtype": out_dtype},
            MemLoc.GM,
        ),
        (
            TileOpCode.INDEX_PUT,
            output,
            [zero, inputs[0]],
            {
                "scatter_mode": "col2im",
                "accumulate": True,
                "output_size": output_size,
                "kernel_size": kernel_size,
                "dilation": dilation,
                "padding": padding,
                "stride": stride,
                "_output_shape": out_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ),
    ]
