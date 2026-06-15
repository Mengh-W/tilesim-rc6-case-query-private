"""Pow expansion for common tensor power cases."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _const_exponent(node):
    args = node.kwargs.get("_args", ())
    if args and isinstance(args[0], (int, float)):
        return args[0]
    return node.kwargs.get("exponent")


@register_expansion("pow")
def expand_pow(node, inputs, output, dtype_expr, shape_expr) -> list:
    exp = _const_exponent(node)
    if exp == 2 and inputs:
        return [(TileOpCode.MUL, output, [inputs[0], inputs[0]], {}, MemLoc.GM)]
    if exp == 0.5 and inputs:
        return [(TileOpCode.SQRT, output, [inputs[0]], {}, MemLoc.GM)]
    # Generic pow has no TileOp today. Use exp(log(x) * scalar) as a roofline
    # approximation when the exponent is scalar; otherwise this still accounts
    # for a representative sequence and keeps lenient batch runs moving.
    return [
        (TileOpCode.LOG, "pow_log", [inputs[0]], {}, MemLoc.GM),
        (TileOpCode.MULS, "pow_scaled", ["pow_log"], {"scalar": exp or 1}, MemLoc.GM),
        (TileOpCode.EXP, output, ["pow_scaled"], {}, MemLoc.GM),
    ]
