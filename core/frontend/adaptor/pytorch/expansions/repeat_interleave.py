"""Approximate repeat_interleave expansion using generated indices plus gather."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


def _prod(shape) -> int:
    return int(math.prod(tuple(shape))) if shape else 1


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


def _normalize_dim(dim, rank):
    if dim is None or rank == 0:
        return None
    dim = int(dim)
    return dim + rank if dim < 0 else dim


def _is_scalar_repeat(value) -> bool:
    return isinstance(value, int) and value >= 0


def _axis_len(shape, axis):
    if not shape:
        return 1
    if axis is None:
        return _prod(shape)
    return shape[axis] if axis < len(shape) and shape[axis] is not None else None


@register_expansion("repeat_interleave")
def expand_repeat_interleave(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate torch/aclnn repeat_interleave as source-index construction plus gather."""
    if not inputs:
        raise ValueError("repeat_interleave expects at least a self tensor")

    in_shape = input_shape(node, 0, fallback=None)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    dim = _arg_or_kwarg(node, ("dim", "axis"), (2, 1), None)
    axis = _normalize_dim(dim, len(in_shape or ()))
    repeats_attr = _arg_or_kwarg(node, ("repeats", "repeat"), (1, 0), None)
    output_size = _arg_or_kwarg(node, ("output_size", "outputSize"), (3, 2), None)
    if output_size is None and out_shape:
        output_size = out_shape[0] if axis is None else out_shape[axis]

    attrs = {
        "dim": dim,
        "axis": 0 if axis is None else axis,
        "output_size": output_size,
        "_output_shape": out_shape,
        "_output_dtype": out_dtype,
    }

    source = inputs[0]
    ops = []
    if axis is None:
        source = "repeat_interleave_flattened"
        ops.append((TileOpCode.VIEW, source, [inputs[0]],
                    {**attrs, "semantic": "flatten self before repeat_interleave",
                     "_output_shape": (_prod(in_shape),) if in_shape is not None else None}, MemLoc.GM))

    scalar_repeats = repeats_attr if _is_scalar_repeat(repeats_attr) else None
    if scalar_repeats == 1:
        if source == output:
            return ops
        ops.append((TileOpCode.COPY, output, [source],
                    {**attrs, "semantic": "repeats=1 fast path/viewcopy"}, MemLoc.GM))
        return ops

    axis_output_len = output_size or _axis_len(out_shape, attrs["axis"])
    index_shape = (axis_output_len,) if axis_output_len is not None else None
    position_name = "repeat_interleave_positions"
    ops.append((TileOpCode.RANGE, position_name, [],
                {**attrs, "start": 0, "end": axis_output_len, "step": 1,
                 "_output_shape": index_shape, "_output_dtype": DType.INT64}, MemLoc.GM))

    if scalar_repeats is not None:
        index_name = "repeat_interleave_src_index"
        ops.append((TileOpCode.DIVS, index_name, [position_name],
                    {**attrs, "scalar": max(1, scalar_repeats), "integer_floor": True,
                     "semantic": "source index = floor(output_index / repeats)",
                     "_output_shape": index_shape, "_output_dtype": DType.INT64}, MemLoc.GM))
        gather_inputs = [source, index_name]
    else:
        repeats = inputs[1] if len(inputs) > 1 else "repeats"
        offsets = "repeat_interleave_repeat_offsets"
        ops.insert(-1, (TileOpCode.CUMSUM, offsets, [repeats],
                        {**attrs, "dim": 0,
                         "semantic": "prefix sum of per-element repeats",
                         "_output_dtype": DType.INT64}, MemLoc.GM))
        gather_inputs = [source, position_name, offsets]

    ops.append((TileOpCode.GATHER, output, gather_inputs,
                {**attrs, "gather_mode": "repeat_interleave",
                 "index_rule": "scalar floor-div indices or searchsorted(cumsum(repeats), arange(output_size))",
                 "semantic": "copy source entries according to repeat_interleave indices"},
                MemLoc.GM))
    return ops
