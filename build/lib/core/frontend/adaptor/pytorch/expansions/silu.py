"""SiLU expansion matching CANN Swish's FP32 compute path."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion


@register_expansion("silu")
def expand_silu(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.silu requires one tensor input")
    if dtype_expr not in {DType.FP16, DType.BF16, DType.FP32}:
        raise ValueError(
            f"aten.silu supports FP16, BF16, and FP32, got {dtype_expr}"
        )

    compute_dtype = DType.FP32
    compute_input = inputs[0]
    compute_output = output
    attrs = {"_output_shape": shape_expr, "_output_dtype": compute_dtype}
    ops = []

    if dtype_expr != compute_dtype:
        compute_input = f"{output}_silu_fp32_input"
        compute_output = f"{output}_silu_fp32_output"
        ops.append((TileOpCode.CAST, compute_input, [inputs[0]], attrs, MemLoc.GM))

    neg = f"{output}_silu_neg"
    exp_neg = f"{output}_silu_exp_neg"
    denominator = f"{output}_silu_denominator"
    ops.extend([
        (TileOpCode.MULS, neg, [compute_input], {**attrs, "scalar": -1.0}, MemLoc.GM),
        (TileOpCode.EXP, exp_neg, [neg], attrs, MemLoc.GM),
        (TileOpCode.ADDS, denominator, [exp_neg], {**attrs, "scalar": 1.0}, MemLoc.GM),
        (TileOpCode.DIV, compute_output, [compute_input, denominator], attrs, MemLoc.GM),
    ])

    if dtype_expr != compute_dtype:
        ops.append((
            TileOpCode.CAST, output, [compute_output],
            {"_output_shape": shape_expr, "_output_dtype": dtype_expr}, MemLoc.GM,
        ))
    return ops
