"""Approximate ACLNN quant convolution expansion with conv + fixpipe proxy ops."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import output_dtype, output_shape


_NULL_NAMES = {None, "None", "none", "nullptr", "NULL", "null"}


def _prod(values) -> int:
    return int(math.prod(tuple(values))) if values else 1


def _arg_or_kwarg(node, name: str, full_index: int, compact_index: int, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    if len(args) > full_index:
        return args[full_index]
    if len(args) > compact_index:
        return args[compact_index]
    return default


def _shape_at(shapes, idx: int):
    return tuple(shapes[idx]) if idx < len(shapes) and shapes[idx] is not None else ()


def _is_tensor_name(value) -> bool:
    return value not in _NULL_NAMES


def _resolve_optional_inputs(inputs):
    """Support both x,w,bias,scale and x,w,scale tensor-input layouts."""
    if len(inputs) < 3:
        raise ValueError("quant_convolution expects input, weight, and scale tensors")
    input_x, weight = inputs[:2]
    if len(inputs) >= 4:
        bias = inputs[2] if _is_tensor_name(inputs[2]) else None
        scale = inputs[3]
    else:
        bias = None
        scale = inputs[2]
    if not _is_tensor_name(scale):
        raise ValueError("quant_convolution expects a non-null scale tensor")
    return input_x, weight, bias, scale


def _dtype_name(dtype) -> str:
    if dtype is None:
        return ""
    if isinstance(dtype, DType):
        return dtype.desc.lower()
    return str(dtype).split(".")[-1].lower()


def _needs_final_cast(dtype) -> bool:
    return _dtype_name(dtype) not in {"", "float32", "fp32"}


@register_expansion("quant_convolution")
def expand_quant_convolution(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate aclnnQuantConvolution as im2col/view + GEMM + bias + scale + dtype fixpipe."""
    input_x, weight, bias, scale = _resolve_optional_inputs(inputs)

    input_shapes = getattr(node, "input_shapes", []) or []
    weight_shape = _shape_at(input_shapes, 1)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    out_channels = max(1, int(weight_shape[0])) if weight_shape else (
        max(1, int(out_shape[1])) if out_shape and len(out_shape) > 1 else 1
    )
    k_dim = max(1, (weight_shape[1] if len(weight_shape) > 1 else 1) * _prod(weight_shape[2:]))
    m_dim = max(1, _prod(out_shape) // max(1, out_channels)) if out_shape else 1
    rank = len(out_shape) if out_shape else 0
    scale_shape = (1, out_channels) + (1,) * max(0, rank - 2)

    attrs = {
        "stride": _arg_or_kwarg(node, "stride", 5, 0, None),
        "padding": _arg_or_kwarg(node, "padding", 6, 1, None),
        "dilation": _arg_or_kwarg(node, "dilation", 7, 2, None),
        "transposed": _arg_or_kwarg(node, "transposed", 8, 3, False),
        "output_padding": _arg_or_kwarg(node, "outputPadding", 9, 4, None),
        "groups": _arg_or_kwarg(node, "groups", 10, 5, 1),
        "offsetx": _arg_or_kwarg(node, "offsetx", 11, 6, 0),
        "roundMode": _arg_or_kwarg(node, "roundMode", 12, 7, ""),
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    lhs = "quant_convolution_im2col"
    rhs = "quant_convolution_weight_matrix"
    conv_out = "quant_convolution_gemm" if bias is not None else "quant_convolution_conv"
    ops = [
        (TileOpCode.VIEW, lhs, [input_x],
         {**attrs, "semantic": "im2col/proxy activation matrix; offsetx padding is recorded but not materialized",
          "_output_shape": (m_dim, k_dim), "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.VIEW, rhs, [weight],
         {**attrs, "semantic": "flattened quant convolution weight matrix",
          "_output_shape": (k_dim, out_channels), "_output_dtype": DType.FP32}, MemLoc.GM),
        (TileOpCode.GEMM, conv_out, [lhs, rhs], {**attrs, "_output_dtype": DType.FP32}, MemLoc.L0C),
    ]

    current = conv_out
    if bias is not None:
        current = "quant_convolution_bias"
        ops.append((TileOpCode.ADD, current, [conv_out, bias],
                    {**attrs, "semantic": "add broadcast bias before per-channel scale",
                     "_output_dtype": DType.FP32}, MemLoc.GM))

    scale_bc = "quant_convolution_scale_bc"
    ops.append((TileOpCode.BROADCAST, scale_bc, [scale],
                {**attrs, "semantic": "broadcast per-channel scale",
                 "_output_shape": out_shape, "broadcast_shape": scale_shape, "_output_dtype": DType.FP32},
                MemLoc.GM))

    scaled = output
    if attrs["roundMode"] in {"rint", "round", "floor", "ceil"} or _needs_final_cast(out_dtype):
        scaled = "quant_convolution_scaled"
    ops.append((TileOpCode.MUL, scaled, [current, scale_bc],
                {**attrs, "semantic": "apply per-channel quant scale", "_output_dtype": DType.FP32}, MemLoc.GM))
    current = scaled

    if attrs["roundMode"] in {"rint", "round", "floor", "ceil"}:
        rounded = output if not _needs_final_cast(out_dtype) else "quant_convolution_rounded"
        ops.append((TileOpCode.ROUND, rounded, [current],
                    {**attrs, "semantic": f"roundMode={attrs['roundMode']}"}, MemLoc.GM))
        current = rounded

    if current != output:
        ops.append((TileOpCode.CAST, output, [current],
                    {**attrs, "semantic": "cast to output dtype", "_output_dtype": out_dtype}, MemLoc.GM))
    return ops
