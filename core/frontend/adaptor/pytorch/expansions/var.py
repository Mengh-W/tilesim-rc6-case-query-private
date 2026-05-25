"""Var expansion: E[x^2] - (E[x])^2."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("var")
def expand_var(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MUL, "var_sq", [inputs[0], inputs[0]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "var_sum_sq", ["var_sq"], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "var_sum", [inputs[0]], {}, MemLoc.GM),
        (TileOpCode.DIVS, "var_mean_sq", ["var_sum_sq"], {}, MemLoc.GM),
        (TileOpCode.DIVS, "var_mean", ["var_sum"], {}, MemLoc.GM),
        (TileOpCode.MUL, "var_mean2", ["var_mean", "var_mean"], {}, MemLoc.GM),
        (TileOpCode.SUB, output, ["var_mean_sq", "var_mean2"], {}, MemLoc.GM),
    ]
