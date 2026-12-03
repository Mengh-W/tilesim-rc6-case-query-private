"""LayerNorm expansion: reduction + variance + affine normalization."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _normalized_shape(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("normalized_shape")
    if value is None:
        args = kwargs.get("_args") or []
        value = args[0] if args else None
    if value is None:
        return ()
    if isinstance(value, int):
        return (value,)
    return tuple(value)


def _reduce_axes(input_shape, normalized_shape):
    if not normalized_shape:
        return (-1,), input_shape[-1:] if input_shape else ()
    rank = len(input_shape)
    count = len(normalized_shape)
    return tuple(range(rank - count, rank)), normalized_shape


def _mean_shape(input_shape, axes):
    shape = list(input_shape)
    for axis in axes:
        shape[axis] = 1
    return tuple(shape)


def _eps(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    if "eps" in kwargs:
        return kwargs["eps"]
    args = kwargs.get("_args") or []
    return args[-1] if args and isinstance(args[-1], float) else 1e-5


def _output_dtype(node, idx, fallback):
    dtypes = getattr(node, "output_dtypes", []) or []
    return dtypes[idx] if idx < len(dtypes) else fallback


def _expand_layer_norm_common(node, inputs, output):
    input_shape = tuple(node.input_shapes[0]) if getattr(node, "input_shapes", None) else tuple(node.output_shapes[0])
    axes, norm_shape = _reduce_axes(input_shape, _normalized_shape(node))
    reduce_count = math.prod(norm_shape) if norm_shape else (input_shape[-1] if input_shape else 1)
    mean_shape = tuple(node.output_shapes[1]) if len(getattr(node, "output_shapes", [])) > 1 else _mean_shape(input_shape, axes)
    rstd_shape = tuple(node.output_shapes[2]) if len(getattr(node, "output_shapes", [])) > 2 else mean_shape

    mean_out = node.outputs[1] if len(getattr(node, "outputs", [])) > 1 else "layer_norm_mean"
    rstd_out = node.outputs[2] if len(getattr(node, "outputs", [])) > 2 else "layer_norm_rstd"
    output_dtype = _output_dtype(node, 0, DType.FP32)
    mean_dtype = _output_dtype(node, 1, DType.FP32)
    rstd_dtype = _output_dtype(node, 2, DType.FP32)

    ops = [
        (TileOpCode.REDUCE_SUM, "layer_norm_sum", [inputs[0]], {"reduce_axis": axes, "_output_shape": mean_shape, "_output_dtype": mean_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, mean_out, ["layer_norm_sum"], {"scalar": reduce_count, "_output_shape": mean_shape, "_output_dtype": mean_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, "layer_norm_mean_bc", [mean_out], {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": mean_dtype}, MemLoc.GM),
        (TileOpCode.SUB, "layer_norm_centered", [inputs[0], "layer_norm_mean_bc"], {"_output_shape": input_shape, "_output_dtype": mean_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "layer_norm_sq", ["layer_norm_centered", "layer_norm_centered"], {"_output_shape": input_shape, "_output_dtype": mean_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "layer_norm_var_sum", ["layer_norm_sq"], {"reduce_axis": axes, "_output_shape": rstd_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, "layer_norm_var", ["layer_norm_var_sum"], {"scalar": reduce_count, "_output_shape": rstd_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, "layer_norm_var_eps", ["layer_norm_var"], {"scalar": _eps(node), "_output_shape": rstd_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.RSQRT, rstd_out, ["layer_norm_var_eps"], {"_output_shape": rstd_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, "layer_norm_rstd_bc", [rstd_out], {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "layer_norm_normed", ["layer_norm_centered", "layer_norm_rstd_bc"], {"_output_shape": input_shape, "_output_dtype": rstd_dtype}, MemLoc.GM),
    ]

    current = "layer_norm_normed"
    if len(inputs) > 1:
        weighted = output if len(inputs) <= 2 else "layer_norm_weighted"
        weighted_dtype = output_dtype if weighted == output else rstd_dtype
        ops.append((TileOpCode.MUL, weighted, [current, inputs[1]], {"_output_shape": input_shape, "_output_dtype": weighted_dtype}, MemLoc.GM))
        current = weighted
    if len(inputs) > 2:
        ops.append((TileOpCode.ADD, output, [current, inputs[2]], {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM))
    elif current != output:
        ops.append((TileOpCode.COPY, output, [current], {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM))
    return ops


@register_expansion("layer_norm")
def expand_layer_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    return _expand_layer_norm_common(node, inputs, output)


@register_expansion("native_layer_norm")
def expand_native_layer_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    return _expand_layer_norm_common(node, inputs, output)
