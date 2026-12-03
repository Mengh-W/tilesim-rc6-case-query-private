"""Pow expansion for observed tensor/scalar ATen overloads."""

import math

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _const_exponent(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    exponent = kwargs.get("exponent")
    if isinstance(exponent, (int, float)):
        return exponent
    # Tensor_Scalar exposes the scalar as the first captured scalar arg.  Do
    # not use this fallback for aten.pow.Scalar, where _args[0] is the base.
    target = str(kwargs.get("_aten_target", getattr(node, "target", "")))
    args = kwargs.get("_args", ())
    if "pow.Scalar" not in target and args and isinstance(args[0], (int, float)):
        return args[0]
    return None


def _const_base(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    base = kwargs.get("self")
    target = str(kwargs.get("_aten_target", getattr(node, "target", "")))
    if isinstance(base, (int, float)) and "pow.Scalar" in target:
        return base
    return None


@register_expansion("pow")
def expand_pow(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.pow requires a tensor operand")
    attrs = {"_output_shape": shape_expr, "_output_dtype": dtype_expr}
    exp = _const_exponent(node)
    if exp == 2:
        return [(TileOpCode.MUL, output, [inputs[0], inputs[0]], attrs, MemLoc.GM)]
    if exp == 0.5:
        return [(TileOpCode.SQRT, output, [inputs[0]], attrs, MemLoc.GM)]

    base = _const_base(node)
    if base is not None:
        if base <= 0:
            raise ValueError("aten.pow.Scalar requires a positive scalar base for semantic expansion")
        return [
            (TileOpCode.MULS, f"{output}_log_base_scaled", [inputs[0]],
             {**attrs, "scalar": math.log(base)}, MemLoc.GM),
            (TileOpCode.EXP, output, [f"{output}_log_base_scaled"], attrs, MemLoc.GM),
        ]

    # Generic pow has no TileOp today. Use exp(log(x) * scalar) as a roofline
    # approximation when the exponent is scalar; otherwise this still accounts
    # for a representative sequence and keeps lenient batch runs moving.
    return [
        (TileOpCode.LOG, f"{output}_log", [inputs[0]], attrs, MemLoc.GM),
        (TileOpCode.MULS, f"{output}_scaled", [f"{output}_log"],
         {**attrs, "scalar": exp if exp is not None else 1}, MemLoc.GM),
        (TileOpCode.EXP, output, [f"{output}_scaled"], attrs, MemLoc.GM),
    ]
