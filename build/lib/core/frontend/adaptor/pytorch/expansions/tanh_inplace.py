"""In-place tanh expansion with stable elementwise semantics."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("tanh_")
def expand_tanh_inplace(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.tanh_ requires one tensor input")
    if dtype_expr not in {DType.FP16, DType.BF16, DType.FP32}:
        raise ValueError(
            f"aten.tanh_ supports FP16, BF16, and FP32, got {dtype_expr}"
        )

    compute_dtype = DType.FP32
    compute_input = inputs[0]
    compute_output = output
    attrs = {"_output_shape": shape_expr, "_output_dtype": compute_dtype}
    ops = []

    if dtype_expr != compute_dtype:
        compute_input = f"{output}_tanh_fp32_input"
        compute_output = f"{output}_tanh_fp32_output"
        ops.append((TileOpCode.CAST, compute_input, [inputs[0]], attrs, MemLoc.GM))

    scaled = f"{output}_tanh_scaled"
    exponent = f"{output}_tanh_exp"
    denominator = f"{output}_tanh_denominator"
    numerator = f"{output}_tanh_two"
    quotient = f"{output}_tanh_quotient"
    ops.extend([
        (TileOpCode.MULS, scaled, [compute_input], {**attrs, "scalar": -2.0}, MemLoc.GM),
        (TileOpCode.EXP, exponent, [scaled], attrs, MemLoc.GM),
        (TileOpCode.ADDS, denominator, [exponent], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.VEC_DUP, numerator, [], {**attrs, "scalar": 2.0}, MemLoc.GM),
        (TileOpCode.DIV, quotient, [numerator, denominator], attrs, MemLoc.GM),
        (TileOpCode.ADDS, compute_output, [quotient], {**attrs, "scalar": -1.0}, MemLoc.GM),
    ])

    if dtype_expr != compute_dtype:
        ops.append((
            TileOpCode.CAST, output, [compute_output],
            {"_output_shape": shape_expr, "_output_dtype": dtype_expr}, MemLoc.GM,
        ))
    return ops
