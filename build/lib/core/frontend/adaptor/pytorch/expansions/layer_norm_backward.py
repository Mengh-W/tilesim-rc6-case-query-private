"""LayerNormBackward expansion: dx, dgamma, and dbeta math semantics."""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _normalized_shape(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("normalized_shape")
    if value is None:
        args = kwargs.get("_args") or []
        for arg in args:
            if isinstance(arg, (list, tuple)) and arg and all(type(d) is int for d in arg):
                value = arg
                break
    if value is None:
        return ()
    if isinstance(value, int):
        return (value,)
    return tuple(value)


def _output_mask(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("output_mask")
    if value is None:
        args = kwargs.get("_args") or []
        for arg in reversed(args):
            if isinstance(arg, (list, tuple)) and len(arg) == 3 and all(isinstance(v, bool) for v in arg):
                value = arg
                break
    if value is None:
        return (True, True, True)
    return tuple(bool(v) for v in value)


def _mean_shape(input_shape, axes):
    shape = list(input_shape)
    for axis in axes:
        shape[axis] = 1
    return tuple(shape)


def _logical_outputs(node):
    outputs = list(getattr(node, "outputs", []) or [])
    if len(outputs) >= 3 and not all(name.startswith(f"{node.name}_") for name in outputs[:3]):
        return outputs[0], outputs[1], outputs[2]
    base = node.name
    return f"{base}_0", f"{base}_1", f"{base}_2"


def _dtype(node, idx, fallback):
    dtypes = getattr(node, "output_dtypes", []) or []
    return dtypes[idx] if idx < len(dtypes) else fallback


@register_expansion("native_layer_norm_backward")
def expand_native_layer_norm_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Expand aten.native_layer_norm_backward into the core gradient formula.

    PyTorch returns gradients only for optional tensors that exist. For example,
    when weight and bias are None, export produces only dx plus getitem(0). The
    expansion still names tuple components as node_0/node_1/node_2 so metadata
    getitem nodes resolve through the normal PyTorch adaptor path.
    """
    if len(inputs) < 4:
        raise ValueError("native_layer_norm_backward expects grad_out, input, mean, and rstd tensors")

    input_shape = tuple(node.input_shapes[1]) if len(node.input_shapes) > 1 else tuple(shape_expr)
    normalized_shape = _normalized_shape(node) or input_shape[-1:]
    norm_rank = len(normalized_shape)
    norm_axes = tuple(range(len(input_shape) - norm_rank, len(input_shape)))
    outer_axes = tuple(range(0, len(input_shape) - norm_rank))
    mean_shape = tuple(node.input_shapes[2]) if len(node.input_shapes) > 2 else _mean_shape(input_shape, norm_axes)
    reduce_count = math.prod(normalized_shape)
    output_mask = _output_mask(node)

    grad_out, x, mean, rstd = inputs[:4]
    weight = inputs[4] if len(inputs) > 4 else None
    bias = inputs[5] if len(inputs) > 5 else None
    dx, dgamma, dbeta = _logical_outputs(node)
    output_dtype = _dtype(node, 0, dtype_expr)

    ops = [
        (TileOpCode.BROADCAST, "layer_norm_backward_mean_bc", [mean],
         {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
        (TileOpCode.SUB, "layer_norm_backward_centered", [x, "layer_norm_backward_mean_bc"],
         {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, "layer_norm_backward_rstd_bc", [rstd],
         {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "layer_norm_backward_xhat", ["layer_norm_backward_centered", "layer_norm_backward_rstd_bc"],
         {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
    ]

    dy_g = grad_out
    if weight is not None:
        ops.extend([
            (TileOpCode.BROADCAST, "layer_norm_backward_weight_bc", [weight],
             {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.MUL, "layer_norm_backward_dy_g", [grad_out, "layer_norm_backward_weight_bc"],
             {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
        ])
        dy_g = "layer_norm_backward_dy_g"

    dy_xhat = "layer_norm_backward_dy_xhat"
    if output_mask[1] and weight is not None:
        ops.extend([
            (TileOpCode.MUL, dy_xhat, [grad_out, "layer_norm_backward_xhat"],
             {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.REDUCE_SUM, dgamma, [dy_xhat],
             {"reduce_axis": outer_axes, "_output_shape": normalized_shape, "_output_dtype": output_dtype}, MemLoc.GM),
        ])

    if output_mask[2] and bias is not None:
        ops.append(
            (TileOpCode.REDUCE_SUM, dbeta, [grad_out],
             {"reduce_axis": outer_axes, "_output_shape": normalized_shape, "_output_dtype": output_dtype}, MemLoc.GM)
        )

    if output_mask[0]:
        if dy_xhat not in {op[1] for op in ops}:
            ops.append(
                (TileOpCode.MUL, dy_xhat, [dy_g, "layer_norm_backward_xhat"],
                 {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM)
            )
        elif dy_g != grad_out:
            dy_xhat = "layer_norm_backward_dyg_xhat"
            ops.append(
                (TileOpCode.MUL, dy_xhat, [dy_g, "layer_norm_backward_xhat"],
                 {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM)
            )

        ops.extend([
            (TileOpCode.REDUCE_SUM, "layer_norm_backward_sum_dyg", [dy_g],
             {"reduce_axis": norm_axes, "_output_shape": mean_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.DIVS, "layer_norm_backward_mean_dyg", ["layer_norm_backward_sum_dyg"],
             {"scalar": reduce_count, "_output_shape": mean_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.REDUCE_SUM, "layer_norm_backward_sum_dyg_xhat", [dy_xhat],
             {"reduce_axis": norm_axes, "_output_shape": mean_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.DIVS, "layer_norm_backward_mean_dyg_xhat", ["layer_norm_backward_sum_dyg_xhat"],
             {"scalar": reduce_count, "_output_shape": mean_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.BROADCAST, "layer_norm_backward_mean_dyg_bc", ["layer_norm_backward_mean_dyg"],
             {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.BROADCAST, "layer_norm_backward_mean_dyg_xhat_bc", ["layer_norm_backward_mean_dyg_xhat"],
             {"broadcast_shape": input_shape, "_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.MUL, "layer_norm_backward_xhat_mean_dyg_xhat",
             ["layer_norm_backward_xhat", "layer_norm_backward_mean_dyg_xhat_bc"],
             {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.SUB, "layer_norm_backward_dx_part1", [dy_g, "layer_norm_backward_mean_dyg_bc"],
             {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.SUB, "layer_norm_backward_dx_part2",
             ["layer_norm_backward_dx_part1", "layer_norm_backward_xhat_mean_dyg_xhat"],
             {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
            (TileOpCode.MUL, dx, ["layer_norm_backward_dx_part2", "layer_norm_backward_rstd_bc"],
             {"_output_shape": input_shape, "_output_dtype": output_dtype}, MemLoc.GM),
        ])

    return ops
