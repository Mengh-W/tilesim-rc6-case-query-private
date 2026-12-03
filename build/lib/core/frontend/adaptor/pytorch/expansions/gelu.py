"""GELU expansion matching the CANN tanh implementation.

The A2/A3 ``aclnnGelu`` formula and the public arch35 ``GeluV2Tanh`` kernel
both simplify the usual tanh approximation to::

    gelu(x) = x / (1 + exp(-sqrt(8 / pi) * (x + 0.044715 * x**3)))

PyTorch's default ``approximate="none"`` uses erf instead.  TileSim does not
yet have an erf instruction model, so that branch intentionally uses this
same CANN tanh chain as a latency proxy; ``map_op`` marks it approximate.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("gelu")
def expand_gelu(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MUL, "gelu_x2", [inputs[0], inputs[0]], {}, MemLoc.GM),
        (TileOpCode.MUL, "gelu_x3", ["gelu_x2", inputs[0]], {}, MemLoc.GM),
        (TileOpCode.MULS, "gelu_cubic", ["gelu_x3"], {"scalar": 0.044715}, MemLoc.GM),
        (TileOpCode.ADD, "gelu_inner", [inputs[0], "gelu_cubic"], {}, MemLoc.GM),
        (TileOpCode.MULS, "gelu_scaled", ["gelu_inner"], {"scalar": -1.595769121}, MemLoc.GM),
        (TileOpCode.EXP, "gelu_exp", ["gelu_scaled"], {}, MemLoc.GM),
        (TileOpCode.ADDS, "gelu_denom", ["gelu_exp"], {"scalar": 1.0}, MemLoc.GM),
        (TileOpCode.DIV, output, [inputs[0], "gelu_denom"], {}, MemLoc.GM),
    ]
