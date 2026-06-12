"""Softmax expansion: reduce_max + broadcast + sub + exp + reduce_sum + broadcast + div."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("softmax")
def expand_softmax(node, inputs, output, dtype_expr, shape_expr) -> list:
    row_max = "softmax_row_max"
    row_max_bc = "softmax_row_max_bc"
    shifted = "softmax_shifted"
    exp = "softmax_exp"
    row_sum = "softmax_row_sum"
    row_sum_bc = "softmax_row_sum_bc"
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim", kwargs.get("axis", -1))
    if dim is None:
        dim = -1
    return [
        (TileOpCode.REDUCE_MAX, row_max, [inputs[0]], {"reduce_axis": dim}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_max_bc, [row_max], {"broadcast_shape": shape_expr}, MemLoc.GM),
        (TileOpCode.SUB, shifted, [inputs[0], row_max_bc], {}, MemLoc.GM),
        (TileOpCode.EXP, exp, [shifted], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, row_sum, [exp], {"reduce_axis": dim}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_sum_bc, [row_sum], {"broadcast_shape": shape_expr}, MemLoc.GM),
        (TileOpCode.DIV, output, [exp, row_sum_bc], {}, MemLoc.GM),
    ]
