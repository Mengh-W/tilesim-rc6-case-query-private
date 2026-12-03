"""ATen remainder expansion preserving the scalar divisor."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _scalar_divisor(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    other = kwargs.get("other")
    if isinstance(other, (int, float)):
        return other
    # tracer 的 _args 用 None 占位 tensor 位置（如 [None, 128]），取第一个真实标量
    args = kwargs.get("_args") or []
    return next(
        (a for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)),
        None,
    )


@register_expansion("remainder")
def expand_remainder(node, inputs, output, dtype_expr, shape_expr) -> list:
    attrs = {"_output_shape": shape_expr, "_output_dtype": dtype_expr}
    scalar = _scalar_divisor(node)
    if len(inputs) == 1 and scalar is not None:
        operands = inputs
        attrs["scalar"] = scalar
    else:
        raise ValueError(
            "the theoretical remainder model currently requires an explicit scalar divisor"
        )
    return [(TileOpCode.REMAINDER, output, operands, attrs, MemLoc.GM)]
