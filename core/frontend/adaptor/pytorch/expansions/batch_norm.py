"""BatchNorm expansion (inference mode): normalize + affine.

Decomposes: y = (x - mean) / sqrt(var + eps) * weight + bias

Roofline-focused: the dominant cost is spatial reduction + elementwise ops.
"""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _spatial_reduce_config(node):
    shape = node.input_shapes[0] if getattr(node, "input_shapes", None) else ()
    if len(shape) <= 1:
        return None, math.prod(shape) if shape else 1
    axes = tuple(i for i in range(len(shape)) if i != 1)
    denom = math.prod(shape[i] for i in axes) if axes else 1
    return axes, denom


@register_expansion("batch_norm")
def expand_batch_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    reduce_axis, reduce_count = _spatial_reduce_config(node)
    ops = [
        # mean(x)
        (TileOpCode.REDUCE_SUM, "bn_sum", [inputs[0]], {"reduce_axis": reduce_axis}, MemLoc.GM),
        (TileOpCode.DIVS, "bn_mean", ["bn_sum"], {"scalar": reduce_count}, MemLoc.GM),
        # x - mean
        (TileOpCode.SUB, "bn_centered", [inputs[0], "bn_mean"], {}, MemLoc.GM),
        # var = mean((x - mean)^2)
        (TileOpCode.MUL, "bn_sq", ["bn_centered", "bn_centered"], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "bn_var_sum", ["bn_sq"], {"reduce_axis": reduce_axis}, MemLoc.GM),
        (TileOpCode.DIVS, "bn_var", ["bn_var_sum"], {"scalar": reduce_count}, MemLoc.GM),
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
