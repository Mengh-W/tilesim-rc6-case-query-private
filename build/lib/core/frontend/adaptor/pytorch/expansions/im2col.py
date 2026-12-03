"""Im2col expansion as sliding-window indexed gather."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


def _pair(node, *names, default):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = None
    for name in names:
        if name in kwargs:
            value = kwargs[name]
            break
    if value is None:
        args = kwargs.get("_args") or []
        arg_index = {
            "kernel_size": 0,
            "kernelSize": 0,
            "dilation": 1,
            "padding": 2,
            "stride": 3,
        }
        for name in names:
            idx = arg_index.get(name)
            if idx is not None and len(args) > idx:
                value = args[idx]
                break
    if value is None:
        value = default
    if isinstance(value, int):
        return (value, value)
    if isinstance(value, (list, tuple)) and len(value) == 1:
        return (int(value[0]), int(value[0]))
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return (int(value[0]), int(value[1]))
    raise ValueError(f"im2col expects scalar or 2-value attr, got {value!r}")


def _infer_output_shape(in_shape, kernel_size, dilation, padding, stride):
    if in_shape is None:
        return None
    rank = len(in_shape)
    if rank not in (3, 4):
        raise ValueError(f"im2col expects 3D or 4D input, got rank {rank}")
    c = in_shape[0] if rank == 3 else in_shape[1]
    h = in_shape[-2]
    w = in_shape[-1]
    kh, kw = kernel_size
    dh, dw = dilation
    ph, pw = padding
    sh, sw = stride
    out_h = (h + 2 * ph - (dh * (kh - 1) + 1)) // sh + 1
    out_w = (w + 2 * pw - (dw * (kw - 1) + 1)) // sw + 1
    if out_h < 1 or out_w < 1:
        raise ValueError(f"im2col inferred invalid spatial output {(out_h, out_w)}")
    flattened = c * kh * kw
    patches = out_h * out_w
    if rank == 3:
        return (flattened, patches)
    return (in_shape[0], flattened, patches)


@register_expansion("im2col")
def expand_im2col(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("im2col expects an input tensor")

    kernel_size = _pair(node, "kernel_size", "kernelSize", default=(1, 1))
    dilation = _pair(node, "dilation", default=(1, 1))
    padding = _pair(node, "padding", default=(0, 0))
    stride = _pair(node, "stride", default=(1, 1))
    in_shape = input_shape(node, fallback=None)
    out_shape = output_shape(
        node,
        fallback=shape_expr if shape_expr is not None else _infer_output_shape(in_shape, kernel_size, dilation, padding, stride),
    )
    out_dtype = output_dtype(node, fallback=dtype_expr)

    return [
        (
            TileOpCode.GATHER,
            output,
            [inputs[0]],
            {
                "gather_mode": "im2col",
                "kernel_size": kernel_size,
                "dilation": dilation,
                "padding": padding,
                "stride": stride,
                "boundary_mode": "zero" if any(padding) else "valid",
                "_output_shape": out_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ),
    ]
