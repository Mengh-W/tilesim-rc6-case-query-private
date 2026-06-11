"""BatchNorm expansion (inference mode): normalize + affine.

Decomposes: y = (x - mean) / sqrt(var + eps) * weight + bias

Roofline-focused: the dominant cost is spatial reduction + elementwise ops.
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("batch_norm")
def expand_batch_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    ops = [
        # mean(x)
        (TileOpCode.REDUCE_SUM, "bn_sum", [inputs[0]], {}, MemLoc.GM),
        (TileOpCode.DIVS, "bn_mean", ["bn_sum"], {}, MemLoc.GM),
        # x - mean
        (TileOpCode.SUB, "bn_centered", [inputs[0], "bn_mean"], {}, MemLoc.GM),
        # var = mean((x - mean)^2)
        (TileOpCode.MUL, "bn_sq", ["bn_centered", "bn_centered"], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "bn_var_sum", ["bn_sq"], {}, MemLoc.GM),
        (TileOpCode.DIVS, "bn_var", ["bn_var_sum"], {}, MemLoc.GM),
        # rstd = 1 / sqrt(var + eps)
        (TileOpCode.ADDS, "bn_var_eps", ["bn_var"], {"scalar": 1e-5}, MemLoc.GM),
        (TileOpCode.RSQRT, "bn_rstd", ["bn_var_eps"], {}, MemLoc.GM),
        # normalize: x_hat = (x - mean) * rstd
        (TileOpCode.MUL, "bn_normed", ["bn_centered", "bn_rstd"], {}, MemLoc.GM),
    ]
    if len(inputs) > 1:
        weighted = output if len(inputs) <= 2 else "bn_weighted"
        ops.append((TileOpCode.MUL, weighted, ["bn_normed", inputs[1]], {}, MemLoc.GM))
        if len(inputs) > 2:
            ops.append((TileOpCode.ADD, output, ["bn_weighted", inputs[2]], {}, MemLoc.GM))
    else:
        ops.append((TileOpCode.MULS, output, ["bn_normed"], {"scalar": 1}, MemLoc.GM))
    return ops
