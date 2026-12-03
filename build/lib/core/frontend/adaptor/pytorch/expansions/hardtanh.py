"""Hardtanh expansion: 2-sided clamp (MINS(x, max) + MAXS(result, min)).

hardtanh(x, min_val, max_val) = clamp(x, min_val, max_val)，默认 [-1, 1]；
复用 clamp 的 MINS/MAXS 标量指令链。min_val/max_val 值不参与成本（数据量驱动），
但两者均存在（默认值），恒发 2 个算子。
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


@register_expansion("hardtanh")
def expand_hardtanh(node, inputs, output, dtype_expr, shape_expr) -> list:
    min_val = _arg(node, "min_val", 1, default=-1.0)
    max_val = _arg(node, "max_val", 2, default=1.0)
    return [
        (TileOpCode.MINS, "hardtanh_max", [inputs[0]], {"scalar": max_val}, MemLoc.GM),
        (TileOpCode.MAXS, output, ["hardtanh_max"], {"scalar": min_val}, MemLoc.GM),
    ]
