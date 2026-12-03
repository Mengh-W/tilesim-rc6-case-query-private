"""Clamp expansions: clamp / clamp_min / clamp_max as scalar min/max passes.

CANN aclnnClamp 按 min/max 参数发 1~2 个 scalar 指令（MAXS/MINS）；单边 clamp
只发一个算子，避免固定 2 算子高估。min/max 值本身不参与成本（数据量驱动），
但参数的有无决定算子链（语义分支），必须显式读取。
"""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _arg(node, name, pos, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    if pos < len(args):
        return args[pos]
    return default


@register_expansion("clamp_")
@register_expansion("clamp")
def expand_clamp(node, inputs, output, dtype_expr, shape_expr) -> list:
    min_ = _arg(node, "min", 1, default=None)
    max_ = _arg(node, "max", 2, default=None)
    ops = []
    if min_ is not None:
        dst = f"{output}_clamp_min" if max_ is not None else output
        ops.append((TileOpCode.MAXS, dst, [inputs[0]], {"scalar": min_}, MemLoc.GM))
    if max_ is not None:
        src = ops[-1][1] if ops else inputs[0]
        ops.append((TileOpCode.MINS, output, [src], {"scalar": max_}, MemLoc.GM))
    return ops


@register_expansion("clamp_min")
def expand_clamp_min(node, inputs, output, dtype_expr, shape_expr) -> list:
    min_ = _arg(node, "min", 1, default=None)
    return [(TileOpCode.MAXS, output, [inputs[0]], {"scalar": min_}, MemLoc.GM)]


@register_expansion("clamp_max")
def expand_clamp_max(node, inputs, output, dtype_expr, shape_expr) -> list:
    max_ = _arg(node, "max", 1, default=None)
    return [(TileOpCode.MINS, output, [inputs[0]], {"scalar": max_}, MemLoc.GM)]
