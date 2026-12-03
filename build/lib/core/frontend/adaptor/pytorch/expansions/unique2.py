"""Approximate ACLNN Unique2 expansion."""

import math

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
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


def _as_bool(value) -> bool:
    if isinstance(value, str):
        return value.lower() in {"1", "true", "yes"}
    return bool(value)


def _numel(shape):
    if shape is None:
        return None
    if any(dim in (None, -1) for dim in shape):
        return None
    return int(math.prod(shape))


def _output_names(node, output):
    names = getattr(node, "outputs", None) or []
    if len(names) >= 3:
        return names[0], names[1], names[2]
    if isinstance(output, (list, tuple)) and len(output) >= 3:
        return output[0], output[1], output[2]
    return output, f"{output}_inverse", f"{output}_counts"


@register_expansion("unique2")
def expand_unique2(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Approximate aclnnUnique2/torch.unique as sort plus boundary/cumsum bookkeeping."""
    if not inputs:
        raise ValueError("unique2 expects self input")

    self_name = inputs[0]
    self_shape = input_shape(node, 0, fallback=shape_expr)
    flat_shape = (_numel(self_shape),) if _numel(self_shape) is not None else None
    value_shape = output_shape(node, 0, fallback=flat_shape)
    inverse_shape = output_shape(node, 1, fallback=self_shape)
    counts_shape = output_shape(node, 2, fallback=value_shape)
    value_dtype = output_dtype(node, 0, fallback=dtype_expr)
    inverse_dtype = output_dtype(node, 1, fallback=DType.INT64)
    counts_dtype = output_dtype(node, 2, fallback=DType.INT64)
    value_out, inverse_out, counts_out = _output_names(node, output)

    sorted_attr = _as_bool(_arg_or_kwarg(node, ("sorted",), (1, 0), False))
    return_inverse = _as_bool(_arg_or_kwarg(node, ("returnInverse", "return_inverse"), (2, 1), False))
    return_counts = _as_bool(_arg_or_kwarg(node, ("returnCounts", "return_counts"), (3, 2), False))

    attrs = {
        "sorted": sorted_attr,
        "returnInverse": return_inverse,
        "returnCounts": return_counts,
        "_output_shape": value_shape,
        "_output_dtype": value_dtype,
    }

    flat = "unique2_flatten"
    sorted_values = "unique2_sorted_values"
    sorted_indices = "unique2_sorted_indices"
    prev_values = "unique2_prev_values"
    boundary = "unique2_boundary"
    unique_ids = "unique2_unique_ids"

    ops = [
        (TileOpCode.VIEW, flat, [self_name],
         {**attrs, "semantic": "flatten self for aclnnUnique2", "_output_shape": flat_shape}, MemLoc.GM),
        (TileOpCode.BITSORT, sorted_values, [flat],
         {**attrs, "semantic": "sort flattened values before unique compaction",
          "_output_shape": flat_shape, "_output_dtype": value_dtype}, MemLoc.GM),
        (TileOpCode.SORT_INDICES, sorted_indices, [flat],
         {**attrs, "semantic": "indices of sorted flattened values",
          "_output_shape": flat_shape, "_output_dtype": inverse_dtype}, MemLoc.GM),
        (TileOpCode.GATHER, prev_values, [sorted_values],
         {**attrs, "gather_mode": "adjacent_previous", "semantic": "previous sorted value",
          "_output_shape": flat_shape, "_output_dtype": value_dtype}, MemLoc.GM),
        (TileOpCode.NOT_EQUAL, boundary, [sorted_values, prev_values],
         {**attrs, "first_value_is_unique": True, "semantic": "unique boundary mask",
          "_output_shape": flat_shape, "_output_dtype": DType.INT32}, MemLoc.GM),
        (TileOpCode.CUMSUM, unique_ids, [boundary],
         {**attrs, "semantic": "prefix unique ids, like AdjacentDifference + Cumsum",
          "_output_shape": flat_shape, "_output_dtype": inverse_dtype}, MemLoc.GM),
        (TileOpCode.GATHER, value_out, [sorted_values, boundary],
         {**attrs, "gather_mode": "unique_compact", "semantic": "compact unique values to valueOut",
          "_output_shape": value_shape, "_output_dtype": value_dtype}, MemLoc.GM),
    ]

    if return_inverse or return_counts:
        inverse_zero = "unique2_inverse_zero"
        ops.extend([
            (TileOpCode.VEC_DUP, inverse_zero, [],
             {**attrs, "scalar": 0, "_output_shape": inverse_shape, "_output_dtype": inverse_dtype}, MemLoc.GM),
            (TileOpCode.INDEX_PUT, inverse_out, [inverse_zero, unique_ids, sorted_indices],
             {**attrs, "scatter_mode": "sorted_to_original", "semantic": "inverseOut[sortedIndices] = unique ids",
              "_output_shape": inverse_shape, "_output_dtype": inverse_dtype}, MemLoc.GM),
        ])

    if return_counts:
        ops.append((TileOpCode.REDUCE_SUM, counts_out, [boundary],
                    {**attrs, "reduce_mode": "segment_count", "segment_by": unique_ids,
                     "semantic": "countsOut per unique value, approximated as segment count",
                     "_output_shape": counts_shape, "_output_dtype": counts_dtype}, MemLoc.GM))
    return ops
