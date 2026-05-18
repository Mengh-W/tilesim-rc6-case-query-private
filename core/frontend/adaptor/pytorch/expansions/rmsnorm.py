"""RMSNorm expansion: x / sqrt(mean(x^2)) = x / sqrt(sum(x^2) / n)."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("rmsnorm")
def expand_rms_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    pow_name = "rmsnorm_pow"
    sum_name = "rmsnorm_sum"
    mean_name = "rmsnorm_mean"
    sqrt_name = "rmsnorm_sqrt"
    n = shape_expr[-1]  # reduce axis dimension size
    return [
        (TileOpCode.MUL, pow_name, [inputs[0], inputs[0]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, sum_name, [pow_name], {"reduce_axis": -1}, MemLoc.GM),
        (TileOpCode.DIVS, mean_name, [sum_name], {"scalar": n}, MemLoc.GM),
        (TileOpCode.SQRT, sqrt_name, [mean_name], {}, MemLoc.GM),
        (TileOpCode.DIV, output, [inputs[0], sqrt_name], {}, MemLoc.GM),
    ]
