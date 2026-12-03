"""ATen tensor fill expansion with an explicit scalar value."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _fill_value(node, inputs):
    kwargs = getattr(node, "kwargs", {}) or {}
    if "value" in kwargs:
        return kwargs["value"]
    positional = list(kwargs.get("_args") or [])
    if positional:
        return positional[0]
    # torch trace 里 fill_ 的标量常以 0 维张量（lift_fresh，shape ()）作为第二个
    # 输入进入 inputs，而不是作为标量进 kwargs。VEC_DUP 的周期数只与张量大小
    # 有关、与填充值无关，占位 0 即可保证计费正确。
    if len(inputs) >= 2:
        return 0
    raise ValueError("aten.fill/fill_ requires a scalar value")


@register_expansion("fill_")
def expand_fill(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.fill/fill_ requires one tensor input")
    return [(
        TileOpCode.VEC_DUP,
        output,
        [],
        {
            "scalar": _fill_value(node, inputs),
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]


def _expand_zero(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) != 1:
        raise ValueError("aten.zero/zero_ requires one tensor input")
    return [(
        TileOpCode.VEC_DUP,
        output,
        [],
        {
            "scalar": 0,
            "inplace": True,
            "_output_shape": shape_expr,
            "_output_dtype": dtype_expr,
        },
        MemLoc.GM,
    )]


register_expansion("zero")(_expand_zero)
register_expansion("zero_")(_expand_zero)
