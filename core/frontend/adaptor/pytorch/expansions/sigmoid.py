"""Sigmoid expansion: 1 / (1 + exp(-x))."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("sigmoid")
def expand_sigmoid(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MULS, "sig_neg", [inputs[0]], {"scalar": -1}, MemLoc.GM),
        (TileOpCode.EXP, "sig_exp", ["sig_neg"], {}, MemLoc.GM),
        (TileOpCode.ADDS, "sig_plus1", ["sig_exp"], {"scalar": 1}, MemLoc.GM),
        (TileOpCode.DIVS, output, ["sig_plus1"], {"scalar": 1}, MemLoc.GM),
    ]
