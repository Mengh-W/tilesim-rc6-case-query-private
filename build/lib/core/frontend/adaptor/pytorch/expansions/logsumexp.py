"""Stable logsumexp expansion: max + log(sum(exp(x - max)))."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape, reduced_shape
from .registry import register_expansion


def _axis(node, rank):
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim", kwargs.get("axis"))
    if dim is None:
        args = kwargs.get("_args") or []
        dim = args[1] if len(args) > 1 else None
    if isinstance(dim, (tuple, list)):
        if len(dim) != 1:
            raise ValueError("logsumexp expansion currently requires one reduction dim")
        dim = dim[0]
    return -1 if dim is None else int(dim)


def _keepdim(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    value = kwargs.get("keepdim", kwargs.get("keep_dims"))
    if value is None:
        args = kwargs.get("_args") or []
        value = args[2] if len(args) > 2 else False
    return bool(value)


@register_expansion("logsumexp")
def expand_logsumexp(node, inputs, output, dtype_expr, shape_expr) -> list:
    if not inputs:
        raise ValueError("aten.logsumexp requires a tensor input")
    in_shape = input_shape(node, 0, fallback=shape_expr)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    axis = _axis(node, len(in_shape))
    keepdim = _keepdim(node)
    stat_shape = reduced_shape(in_shape, axis, keepdim=keepdim)
    stat_keep_shape = reduced_shape(in_shape, axis, keepdim=True)

    input_dtypes = getattr(node, "input_dtypes", None) or []
    input_dtype = input_dtypes[0] if input_dtypes else dtype_expr
    promote = input_dtype in {DType.FP16, DType.BF16}
    compute_dtype = DType.FP32 if promote else input_dtype
    src = f"{output}_compute_input" if promote else inputs[0]
    ops = []
    if promote:
        ops.append((TileOpCode.CAST, src, [inputs[0]],
                    {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM))

    row_max = f"{output}_max"
    max_bc = f"{output}_max_bc"
    shifted = f"{output}_shifted"
    exp = f"{output}_exp"
    sum_exp = f"{output}_sum_exp"
    log_sum = f"{output}_log_sum"
    ops.extend([
        (TileOpCode.REDUCE_MAX, row_max, [src],
        {"reduce_axis": axis, "keepdim": True, "independent_reductions": True,
         "_output_shape": stat_keep_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, max_bc, [row_max],
         {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, shifted, [src, max_bc],
         {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.EXP, exp, [shifted],
         {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, sum_exp, [exp],
        {"reduce_axis": axis, "keepdim": True, "independent_reductions": True,
         "_output_shape": stat_keep_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.LOG, log_sum, [sum_exp],
         {"_output_shape": stat_keep_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ADD, output, [log_sum, row_max],
         {"_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])
    if promote and out_dtype != compute_dtype:
        casted = f"{output}_compute_output"
        ops[-1] = (TileOpCode.ADD, casted, [log_sum, row_max],
                   {"_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM)
        ops.append((TileOpCode.CAST, output, [casted],
                    {"_output_shape": out_shape, "_output_dtype": out_dtype}, MemLoc.GM))
    return ops
