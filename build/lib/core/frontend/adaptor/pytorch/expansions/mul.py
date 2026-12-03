"""ATen tensor/scalar multiplication with explicit scalar semantics."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _scalar_multiplier(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    other = kwargs.get("other")
    if isinstance(other, (int, float)):
        return other
    # tracer 的 _args 用 None 占位 tensor 位置（如 [None, 0.125]），取第一个真实标量
    args = kwargs.get("_args") or []
    return next(
        (a for a in args if isinstance(a, (int, float)) and not isinstance(a, bool)),
        None,
    )


@register_expansion("mul")
@register_expansion("multiply")
def expand_mul(node, inputs, output, dtype_expr, shape_expr) -> list:
    scalar = _scalar_multiplier(node)
    if len(inputs) >= 2:
        return [(TileOpCode.MUL, output, inputs[:2], {}, MemLoc.GM)]
    if len(inputs) == 1 and scalar is not None:
        return [(TileOpCode.MULS, output, [inputs[0]], {"scalar": scalar}, MemLoc.GM)]
    raise ValueError("aten.mul requires a tensor multiplier or an explicit scalar multiplier")
