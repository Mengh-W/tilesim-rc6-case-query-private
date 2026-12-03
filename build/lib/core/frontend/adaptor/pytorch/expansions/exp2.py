"""ATen exp2 expansion matching the CANN base-2 exp path."""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("exp2")
def expand_exp2(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.exp2 requires one tensor input")
    scaled = "exp2_scaled_ln2"
    return [
        (TileOpCode.MULS, scaled, [inputs[0]], {"scalar": math.log(2.0)}, MemLoc.GM),
        (TileOpCode.EXP, output, [scaled], {}, MemLoc.GM),
    ]
