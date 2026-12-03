"""MSE loss expansion: (input - target)^2 with optional reduction."""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _numel(shape):
    return math.prod(shape) if shape else 1


def _reduction(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    reduction = kwargs.get("reduction", kwargs.get("_args", [None])[-1] if kwargs.get("_args") else "mean")
    if isinstance(reduction, int):
        return ["none", "mean", "sum"][reduction] if 0 <= reduction <= 2 else "mean"
    return reduction or "mean"


@register_expansion("mse_loss")
def expand_mse_loss(node, inputs, output, dtype_expr, shape_expr) -> list:
    diff = "mse_loss_diff"
    sq = "mse_loss_sq"
    reduction = _reduction(node)
    ops = [
        (TileOpCode.SUB, diff, [inputs[0], inputs[1]], {}, MemLoc.GM),
        (TileOpCode.MUL, sq, [diff, diff], {}, MemLoc.GM),
    ]
    if reduction == "none":
        ops.append((TileOpCode.COPY, output, [sq], {}, MemLoc.GM))
        return ops

    sum_name = output if reduction == "sum" else "mse_loss_sum"
    ops.append((TileOpCode.REDUCE_SUM, sum_name, [sq], {"reduce_axis": None}, MemLoc.GM))
    if reduction == "mean":
        input_shape = node.input_shapes[0] if getattr(node, "input_shapes", None) else shape_expr
        ops.append((TileOpCode.DIVS, output, [sum_name], {"scalar": _numel(input_shape)}, MemLoc.GM))
    return ops
