"""Clamp expansion using existing scalar min/max TileOpCode primitives."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _clamp_bound(node, name: str, positional_index: int):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    return args[positional_index] if len(args) > positional_index else None


@register_expansion("clamp")
def expand_clamp(node, inputs, output, dtype_expr, shape_expr) -> list:
    min_val = _clamp_bound(node, "min", 0)
    max_val = _clamp_bound(node, "max", 1)

    ops = []
    current = inputs[0]
    if max_val is not None:
        ops.append((TileOpCode.MINS, "clamp_max", [current], {"scalar": max_val}, MemLoc.GM))
        current = "clamp_max"
    if min_val is not None:
        ops.append((TileOpCode.MAXS, output, [current], {"scalar": min_val}, MemLoc.GM))
    elif current != output:
        ops.append((TileOpCode.COPY, output, [current], {}, MemLoc.GM))
    return ops


@register_expansion("clamp_max")
def expand_clamp_max(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Clamp upper bound: out = min(input, max)."""
    max_val = _clamp_bound(node, "max", 0)
    if max_val is not None:
        return [(TileOpCode.MINS, output, [inputs[0]], {"scalar": max_val}, MemLoc.GM)]
    if len(inputs) > 1:
        return [(TileOpCode.MIN, output, [inputs[0], inputs[1]], {}, MemLoc.GM)]
    raise ValueError("clamp_max expects a scalar max attr or a tensor max input")
