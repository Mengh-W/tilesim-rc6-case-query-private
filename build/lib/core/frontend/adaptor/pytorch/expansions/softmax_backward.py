"""Softmax backward expansion: grad_x = g·y − y·Σ(g·y) along dim."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape
from .registry import register_expansion


def _axis(node) -> int:
    """归约轴：优先读 kwargs dim；concrete trace 缺失时回退最后维。"""
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim", kwargs.get("axis"))
    if dim is None:
        args = kwargs.get("_args") or []
        dim = args[2] if len(args) > 2 else None
    if dim is None:
        return -1
    rank = len(input_shape(node, 0) or ())
    axis = int(dim)
    if axis < 0:
        axis += rank
    return axis


@register_expansion("_softmax_backward_data")
def expand_softmax_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    """反向 softmax：grad_x = grad_output·output − output·Σ(grad_output·output)。

    与 CANN `ops-nn/activation/softmax_grad` 公式一致
    （out = gradOutput·output − sum(gradOutput·output)·output，沿 softmax 轴）。
    """
    axis = _axis(node)
    gy = "softmax_bwd_gy"
    s = "softmax_bwd_sum"
    s_bc = "softmax_bwd_sum_bc"
    sy = "softmax_bwd_sy"
    return [
        (TileOpCode.MUL, gy, [inputs[0], inputs[1]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, s, [gy], {"reduce_axis": axis}, MemLoc.GM),
        (TileOpCode.BROADCAST, s_bc, [s], {"broadcast_shape": shape_expr}, MemLoc.GM),
        (TileOpCode.MUL, sy, [s_bc, inputs[1]], {}, MemLoc.GM),
        (TileOpCode.SUB, output, [gy, sy], {}, MemLoc.GM),
    ]
