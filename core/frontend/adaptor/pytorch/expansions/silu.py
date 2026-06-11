"""SiLU expansion: x * sigmoid(x) = x * exp(x) / (exp(x) + 1)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("silu")
def expand_silu(node, inputs, output, dtype_expr, shape_expr) -> list:
    exp_name = "silu_exp"
    plus1_name = "silu_plus1"
    sig_name = "silu_sig"
    return [
        (TileOpCode.MULS, "silu_neg", [inputs[0]], {"scalar": -1}, MemLoc.GM),
        (TileOpCode.EXP, exp_name, ["silu_neg"], {}, MemLoc.GM),
        (TileOpCode.ADDS, plus1_name, [exp_name], {"scalar": 1}, MemLoc.GM),
        (TileOpCode.DIVS, sig_name, [plus1_name], {"scalar": 1}, MemLoc.GM),
        (TileOpCode.MUL, output, [inputs[0], sig_name], {}, MemLoc.GM),
    ]
