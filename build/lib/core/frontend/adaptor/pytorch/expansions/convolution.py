"""Approximate convolution forward expansion using an im2col-style GEMM proxy."""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import output_dtype, output_shape


def _prod(values) -> int:
    return int(math.prod(tuple(values))) if values else 1


def _arg_or_kwarg(node, name: str, arg_index: int, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    return args[arg_index] if len(args) > arg_index else default


def _conv_attr(node, name: str, full_index: int, compact_index: int, default=None):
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


def _groups(node) -> int:
    groups = _conv_attr(node, "groups", 8, 5, 1)
    try:
        return max(1, int(groups))
    except (TypeError, ValueError):
        return 1


def _kernel_prod(weight_shape) -> int:
    return _prod(weight_shape[2:]) if len(weight_shape) > 2 else 1


def _conv_out_channels(node, weight_shape, out_shape) -> int:
    transposed = bool(_conv_attr(node, "transposed", 6, 3, False))
    if not weight_shape:
        return max(1, int(out_shape[1])) if len(out_shape) > 1 else 1
    if transposed and len(weight_shape) > 1:
        return max(1, int(weight_shape[1]) * _groups(node))
    return max(1, int(weight_shape[0]))


def _register(names):
    def deco(fn):
        for name in names:
            register_expansion(name)(fn)
        return fn
    return deco


@_register(("convolution", "conv1d", "conv2d"))
def expand_convolution(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate convolution as im2col/view + GEMM, optionally followed by bias add."""
    if len(inputs) < 2:
        raise ValueError("convolution expects input and weight tensors")

    input_x, weight = inputs[:2]
    bias = inputs[2] if len(inputs) > 2 else None
    input_shapes = getattr(node, "input_shapes", []) or []
    weight_shape = _shape_at(input_shapes, 1)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    out_channels = _conv_out_channels(node, weight_shape, out_shape or ())
    groups = _groups(node)
    k_dim = max(1, (weight_shape[1] if len(weight_shape) > 1 else 1) * _kernel_prod(weight_shape))
    m_dim = max(1, _prod(out_shape) // max(1, out_channels)) if out_shape else 1

    lhs = "convolution_im2col"
    rhs = "convolution_weight_matrix"
    gemm_out = output if bias is None else "convolution_gemm"
    attrs = {
        "stride": _conv_attr(node, "stride", 3, 0, None),
        "padding": _conv_attr(node, "padding", 4, 1, None),
        "dilation": _conv_attr(node, "dilation", 5, 2, None),
        "transposed": _conv_attr(node, "transposed", 6, 3, False),
        "output_padding": _conv_attr(node, "output_padding", 7, 4, None),
        "groups": groups,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }
    ops = [
        (TileOpCode.VIEW, lhs, [input_x],
         {**attrs, "semantic": "im2col/proxy activation matrix", "_output_shape": (m_dim, k_dim)}, MemLoc.GM),
        (TileOpCode.VIEW, rhs, [weight],
         {**attrs, "semantic": "flattened convolution weight matrix", "_output_shape": (k_dim, out_channels)},
         MemLoc.GM),
        # GEMM 的 C 用展平 2D 形状 (M, out_channels)，与 A/B 对齐；卷积的原始
        # N 维输出形状只保留在 bias-ADD 或最终 output 上（数据量一致）。
        (TileOpCode.GEMM, gemm_out, [lhs, rhs],
         {**attrs, "_output_shape": (m_dim, out_channels)}, MemLoc.L0C),
    ]
    if bias is not None:
        ops.append((TileOpCode.ADD, output, [gemm_out, bias],
                    {**attrs, "semantic": "add broadcast bias"}, MemLoc.GM))
    return ops
