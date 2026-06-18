"""GELU expansion: GELU(x) ≈ x * sigmoid(1.702 * x)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("gelu")
def expand_gelu(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MULS, "gelu_scaled", [inputs[0]], {"scalar": 1.702}, MemLoc.GM),
        (TileOpCode.EXP, "gelu_exp", ["gelu_scaled"], {}, MemLoc.GM),
        (TileOpCode.ADDS, "gelu_exp_plus1", ["gelu_exp"], {"scalar": 1}, MemLoc.GM),
        (TileOpCode.DIV, "gelu_sig", ["gelu_exp", "gelu_exp_plus1"], {}, MemLoc.GM),
        (TileOpCode.MUL, output, [inputs[0], "gelu_sig"], {}, MemLoc.GM),
    ]
