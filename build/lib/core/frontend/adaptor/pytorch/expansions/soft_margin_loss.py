"""SoftMarginLoss expansion: log(1 + exp(-input * target))."""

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


@register_expansion("soft_margin_loss")
def expand_soft_margin_loss(node, inputs, output, dtype_expr, shape_expr) -> list:
    mul = "soft_margin_mul"
    neg = "soft_margin_neg"
    exp = "soft_margin_exp"
    plus1 = "soft_margin_plus1"
    elem = "soft_margin_elem"
    reduction = _reduction(node)
    ops = [
        (TileOpCode.MUL, mul, [inputs[0], inputs[1]], {}, MemLoc.GM),
        (TileOpCode.MULS, neg, [mul], {"scalar": -1}, MemLoc.GM),
        (TileOpCode.EXP, exp, [neg], {}, MemLoc.GM),
        (TileOpCode.ADDS, plus1, [exp], {"scalar": 1}, MemLoc.GM),
        (TileOpCode.LOG, elem, [plus1], {}, MemLoc.GM),
    ]
    if reduction == "none":
        ops.append((TileOpCode.COPY, output, [elem], {}, MemLoc.GM))
        return ops

    sum_name = output if reduction == "sum" else "soft_margin_sum"
    ops.append((TileOpCode.REDUCE_SUM, sum_name, [elem], {"reduce_axis": None}, MemLoc.GM))
    if reduction == "mean":
        input_shape = node.input_shapes[0] if getattr(node, "input_shapes", None) else shape_expr
        ops.append((TileOpCode.DIVS, output, [sum_name], {"scalar": _numel(input_shape)}, MemLoc.GM))
    return ops
