"""ATen in-place continuous-uniform fill expansion."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _uniform_attrs(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    positional = list(kwargs.get("_args") or [])
    low = kwargs.get("from", positional[0] if positional else 0.0)
    high = kwargs.get("to", positional[1] if len(positional) > 1 else 1.0)
    generator = kwargs.get("generator", positional[2] if len(positional) > 2 else None)
    return low, high, generator


def _expand_uniform(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) != 1:
        raise ValueError("aten.uniform_ requires one tensor input")
    low, high, generator = _uniform_attrs(node)
    return [(
        TileOpCode.RANDOM_UNIFORM,
        output,
        [],
        {
            "distribution": "continuous_uniform",
            "low": low,
            "high": high,
            "has_generator": generator is not None,
            "inplace": True,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]


register_expansion("uniform")(_expand_uniform)
register_expansion("uniform_")(_expand_uniform)
