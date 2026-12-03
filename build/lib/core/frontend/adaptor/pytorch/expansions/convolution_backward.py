"""Approximate convolution_backward expansion using executable cube/reduce proxies."""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _prod(values) -> int:
    return int(math.prod(tuple(values))) if values else 1


def _arg_or_kwarg(node, name: str, arg_index: int, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    return args[arg_index] if len(args) > arg_index else default


def _output_mask(node):
    mask = _arg_or_kwarg(node, "output_mask", 7, [True, True, True])
    if mask is None:
        return [True, True, True]
    return list(mask) + [False] * (3 - len(mask))


def _shape_at(shapes, idx: int):
    return tuple(shapes[idx]) if idx < len(shapes) and shapes[idx] is not None else ()


def _dtype_at(dtypes, idx: int, fallback):
    return dtypes[idx] if idx < len(dtypes) else fallback


def _spatial_prod(shape) -> int:
    return _prod(shape[2:]) if len(shape) > 2 else 1


def _kernel_prod(weight_shape) -> int:
    return _prod(weight_shape[2:]) if len(weight_shape) > 2 else 1


def _groups(node) -> int:
    groups = _arg_or_kwarg(node, "groups", 6, 1)
    try:
        return max(1, int(groups))
    except (TypeError, ValueError):
        return 1


def _proxy_gemm(ops, prefix, lhs, rhs, out_name, out_shape, out_dtype, k_dim):
    if not out_shape:
        return
    k_dim = max(1, int(k_dim))
    n_dim = max(1, int(out_shape[-1]))
    lhs_shape = tuple(out_shape[:-1]) + (k_dim,)
    rhs_shape = (k_dim, n_dim)
    lhs_view = f"{prefix}_lhs"
    rhs_view = f"{prefix}_rhs"
    ops.extend([
        (TileOpCode.VIEW, lhs_view, [lhs], {"_output_shape": lhs_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.VIEW, rhs_view, [rhs], {"_output_shape": rhs_shape, "_output_dtype": out_dtype}, MemLoc.GM),
        (TileOpCode.GEMM, out_name, [lhs_view, rhs_view],
         {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.L0C),
    ])


def _logical_output(output_names, output_shapes, output_dtypes, logical_idx, compact_idx, dtype_fallback, shape_fallback=()):
    if len(output_names) >= 3:
        name_idx = logical_idx
    else:
        name_idx = compact_idx
    name = output_names[name_idx] if name_idx < len(output_names) else None
    shape = _shape_at(output_shapes, name_idx) or tuple(shape_fallback or ())
    dtype = _dtype_at(output_dtypes, name_idx, dtype_fallback)
    return name, shape, dtype


@register_expansion("convolution_backward")
def expand_convolution_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate aten.convolution_backward as separate dx/dw GEMMs plus db reduce."""
    if len(inputs) < 3:
        raise ValueError("convolution_backward expects grad_output, input, and weight tensors")

    grad_output, input_x, weight = inputs[:3]
    input_shapes = getattr(node, "input_shapes", []) or []
    output_shapes = getattr(node, "output_shapes", []) or []
    output_dtypes = getattr(node, "output_dtypes", []) or []
    output_names = getattr(node, "outputs", []) or [output]
    mask = _output_mask(node)
    groups = _groups(node)

    grad_output_shape = _shape_at(input_shapes, 0)
    weight_shape = _shape_at(input_shapes, 2)
    kernel_extent = _kernel_prod(weight_shape)
    grad_output_channels = grad_output_shape[1] if len(grad_output_shape) > 1 else 1

    ops = []
    compact_idx = 0

    # outputMask[0]: gradInput.  Each dx element reduces over Cout/group and kernel positions.
    if mask[0]:
        out_name, out_shape, out_dtype = _logical_output(
            output_names, output_shapes, output_dtypes, 0, compact_idx, dtype_expr, shape_expr
        )
        compact_idx += 1
        k_dim = max(1, (grad_output_channels // groups) * kernel_extent)
        if out_name:
            _proxy_gemm(ops, "convolution_backward_grad_input", grad_output, weight,
                        out_name, out_shape, out_dtype, k_dim)

    # outputMask[1]: gradWeight.  Each dw element reduces over batch and output spatial positions.
    if mask[1]:
        out_name, out_shape, out_dtype = _logical_output(
            output_names, output_shapes, output_dtypes, 1, compact_idx, dtype_expr
        )
        compact_idx += 1
        k_dim = max(1, (grad_output_shape[0] if grad_output_shape else 1) * _spatial_prod(grad_output_shape))
        if out_name:
            _proxy_gemm(ops, "convolution_backward_grad_weight", input_x, grad_output,
                        out_name, out_shape, out_dtype, k_dim)

    # outputMask[2]: gradBias = reduce_sum(gradOutput) over N and spatial dimensions.
    if mask[2]:
        out_name, out_shape, out_dtype = _logical_output(
            output_names, output_shapes, output_dtypes, 2, compact_idx, dtype_expr
        )
        compact_idx += 1
        reduce_axes = (0,) + tuple(range(2, len(grad_output_shape)))
        if out_name:
            ops.append((
                TileOpCode.REDUCE_SUM,
                out_name,
                [grad_output],
                {"reduce_axis": reduce_axes, "keepdim": False,
                 "_output_shape": out_shape, "_output_dtype": out_dtype},
                MemLoc.UB,
            ))

    if not ops:
        raise ValueError("convolution_backward output_mask disables all outputs")
    return ops
