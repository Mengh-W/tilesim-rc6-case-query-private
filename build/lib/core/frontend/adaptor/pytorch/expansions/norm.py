"""Norm (L2) expansion: sqrt(sum(x * x))."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import output_dtype, output_shape


@register_expansion("norm")
def expand_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    return [
        (TileOpCode.MUL, "norm_sq", [inputs[0], inputs[0]], {}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, "norm_sum", ["norm_sq"], {}, MemLoc.GM),
        (TileOpCode.SQRT, output, ["norm_sum"], {}, MemLoc.GM),
    ]


def _arg(node, name, pos, default=None):
    kwargs = getattr(node, "kwargs", {}) or {}
    if name in kwargs:
        return kwargs[name]
    args = kwargs.get("_args") or []
    if pos < len(args):
        return args[pos]
    return default


@register_expansion("linalg_vector_norm")
def expand_linalg_vector_norm(node, inputs, output, dtype_expr, shape_expr) -> list:
    """Vector norm by ord（与 lp_norm_v2 kernel 同构）。

    ord=2（默认）：|x|²→sum→sqrt；ord=1：|x|→sum；ord=±inf：|x|→max/min；
    一般 p：|x|^p→sum→^(1/p)。ord/dim 决定语义分支，必须显式读取；keepdim 不参与成本。
    """
    if not inputs:
        raise ValueError("linalg_vector_norm expects an input tensor")
    ord_ = _arg(node, "ord", 1, default=2)
    dim = _arg(node, "dim", 2, default=None)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    attrs = {"reduce_axis": dim, "_output_shape": out_shape, "_output_dtype": out_dtype}

    if ord_ == float("inf"):
        return [(TileOpCode.ABS, "vnorm_abs", [inputs[0]], {}, MemLoc.GM),
                (TileOpCode.REDUCE_MAX, output, ["vnorm_abs"], dict(attrs), MemLoc.GM)]
    if ord_ == float("-inf"):
        return [(TileOpCode.ABS, "vnorm_abs", [inputs[0]], {}, MemLoc.GM),
                (TileOpCode.REDUCE_MIN, output, ["vnorm_abs"], dict(attrs), MemLoc.GM)]
    if ord_ == 1:
        return [(TileOpCode.ABS, "vnorm_abs", [inputs[0]], {}, MemLoc.GM),
                (TileOpCode.REDUCE_SUM, output, ["vnorm_abs"], dict(attrs), MemLoc.GM)]
    if ord_ == 2 or ord_ is None:
        return [(TileOpCode.MUL, "vnorm_sq", [inputs[0], inputs[0]], {}, MemLoc.GM),
                (TileOpCode.REDUCE_SUM, "vnorm_sum", ["vnorm_sq"], dict(attrs), MemLoc.GM),
                (TileOpCode.SQRT, output, ["vnorm_sum"], dict(attrs), MemLoc.GM)]
    # 一般 p：‖x‖p = (Σ|x|^p)^(1/p)
    return [(TileOpCode.ABS, "vnorm_abs", [inputs[0]], {}, MemLoc.GM),
            (TileOpCode.POW, "vnorm_pow", ["vnorm_abs"], {"scalar": ord_}, MemLoc.GM),
            (TileOpCode.REDUCE_SUM, "vnorm_sum", ["vnorm_pow"], dict(attrs), MemLoc.GM),
            (TileOpCode.POW, output, ["vnorm_sum"], {"scalar": 1.0 / ord_}, MemLoc.GM)]
