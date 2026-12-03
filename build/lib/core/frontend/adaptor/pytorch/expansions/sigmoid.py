"""Sigmoid expansion matching the A2/A3 AscendC implementation."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


def _expand_sigmoid(inputs, output, dtype_expr, shape_expr, prefix: str) -> list:
    """Expand ``1 / (1 + exp(-x))`` using the CANN arch22 instruction chain.

    CANN promotes FP16/BF16 inputs to FP32 for the vector math and casts the
    result back.  Keeping the explicit all-ones tensor is intentional: it
    models the source ``Duplicate`` followed by ``Div`` and avoids the overflow
    in the previous algebraic form ``exp(x) / (exp(x) + 1)``.
    """
    in_dtype = dtype_expr
    compute_dtype = DType.FP32 if in_dtype in {DType.FP16, DType.BF16} else in_dtype
    compute_input = inputs[0]
    result = output
    ops = []

    if compute_dtype != in_dtype:
        compute_input = f"{prefix}_compute_x"
        ops.append((
            TileOpCode.CAST, compute_input, [inputs[0]],
            {"_output_shape": shape_expr, "_output_dtype": compute_dtype}, MemLoc.GM,
        ))
        result = f"{prefix}_compute_out"

    attrs = {"_output_shape": shape_expr, "_output_dtype": compute_dtype}
    neg_x = f"{prefix}_neg_x"
    exp_neg_x = f"{prefix}_exp_neg_x"
    denom = f"{prefix}_denom"
    one = f"{prefix}_one"
    ops.extend([
        (TileOpCode.MULS, neg_x, [compute_input],
         {**attrs, "scalar": -1.0}, MemLoc.GM),
        (TileOpCode.EXP, exp_neg_x, [neg_x], attrs, MemLoc.GM),
        (TileOpCode.ADDS, denom, [exp_neg_x],
         {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.VEC_DUP, one, [],
         {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.DIV, result, [one, denom], attrs, MemLoc.GM),
    ])

    if compute_dtype != in_dtype:
        ops.append((
            TileOpCode.CAST, output, [result],
            {"_output_shape": shape_expr, "_output_dtype": in_dtype}, MemLoc.GM,
        ))
    return ops


@register_expansion("sigmoid")
def expand_sigmoid(node, inputs, output, dtype_expr, shape_expr) -> list:
    return _expand_sigmoid(inputs, output, dtype_expr, shape_expr, "sig")


@register_expansion("sigmoid_")
def expand_sigmoid_inplace(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.sigmoid_ requires one tensor input")
    return _expand_sigmoid(inputs, output, dtype_expr, shape_expr, f"{output}_sig")
