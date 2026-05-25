"""Sigmoid expansion: exp(x) / (exp(x) + 1)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("sigmoid")
def expand_sigmoid(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.EXP, "sig_exp", [inputs[0]], {}, MemLoc.GM),
        (TileOpCode.ADDS, "sig_plus1", ["sig_exp"], {}, MemLoc.GM),
        (TileOpCode.DIV, output, ["sig_exp", "sig_plus1"], {}, MemLoc.GM),
    ]
