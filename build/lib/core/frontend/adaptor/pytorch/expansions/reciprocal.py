"""Reciprocal expansion matching the A2/A3 broadcast-one VDIV path."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("reciprocal")
def expand_reciprocal(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.reciprocal requires one tensor input")

    compute_dtype = DType.FP32 if dtype_expr == DType.FP16 else dtype_expr
    attrs = {"_output_shape": shape_expr, "_output_dtype": compute_dtype}
    compute_input = inputs[0]
    compute_output = output
    ops = []

    if compute_dtype != dtype_expr:
        compute_input = f"{output}_reciprocal_fp32_input"
        compute_output = f"{output}_reciprocal_fp32_output"
        ops.append((
            TileOpCode.CAST, compute_input, [inputs[0]], attrs, MemLoc.GM,
        ))

    one = f"{output}_reciprocal_one"
    ops.extend([
        (TileOpCode.VEC_DUP, one, [], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.DIV, compute_output, [one, compute_input], attrs, MemLoc.GM),
    ])

    if compute_dtype != dtype_expr:
        ops.append((
            TileOpCode.CAST, output, [compute_output],
            {"_output_shape": shape_expr, "_output_dtype": dtype_expr}, MemLoc.GM,
        ))
    return ops
