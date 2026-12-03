"""Softmax expansion: reduce_max + broadcast + sub + exp + reduce_sum + broadcast + div.

FP16/BF16 输入提升到 FP32 计算、结果 cast 回输出 dtype（FP32 提升逻辑自 master 合入）。
"""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape, reduced_shape
from .registry import register_expansion


def _softmax_axis(node) -> int:
    """softmax 的归约轴：优先读 torch 的 dim；concrete trace 不填充 kwargs 时回退 -1（最后维）。"""
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim", kwargs.get("axis"))
    if dim is None:
        return -1
    rank = len(input_shape(node, 0) or ())
    axis = int(dim)
    if axis < 0:
        axis += rank
    return axis


@register_expansion("softmax")
def expand_softmax(node, inputs, output, dtype_expr, shape_expr) -> list:
    axis = _softmax_axis(node)
    in_shape = input_shape(node, fallback=shape_expr)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    stat_shape = reduced_shape(in_shape, axis, keepdim=True)

    input_dtypes = getattr(node, "input_dtypes", None) or []
    input_dtype = input_dtypes[0] if input_dtypes else dtype_expr
    promote_to_fp32 = input_dtype in {DType.FP16, DType.BF16}
    compute_dtype = DType.FP32 if promote_to_fp32 else input_dtype
    compute_input = "softmax_compute_input"
    compute_output = "softmax_compute_output"
    compute_src = compute_input if promote_to_fp32 else inputs[0]
    normalized = compute_output if compute_dtype != out_dtype else output

    row_max = "softmax_row_max"
    row_max_bc = "softmax_row_max_bc"
    shifted = "softmax_shifted"
    exp = "softmax_exp"
    row_sum = "softmax_row_sum"
    row_sum_bc = "softmax_row_sum_bc"

    ops = []
    if promote_to_fp32:
        ops.append((
            TileOpCode.CAST,
            compute_input,
            [inputs[0]],
            {"_output_shape": in_shape, "_output_dtype": DType.FP32},
            MemLoc.GM,
        ))
    ops.extend([
        (TileOpCode.REDUCE_MAX, row_max, [compute_src],
         {"reduce_axis": axis, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_max_bc, [row_max],
         {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, shifted, [compute_src, row_max_bc],
         {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.EXP, exp, [shifted],
         {"_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.REDUCE_SUM, row_sum, [exp],
         {"reduce_axis": axis, "_output_shape": stat_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.BROADCAST, row_sum_bc, [row_sum],
         {"broadcast_shape": in_shape, "_output_shape": in_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.DIV, normalized, [exp, row_sum_bc],
         {"_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])
    if normalized != output:
        ops.append((
            TileOpCode.CAST,
            output,
            [normalized],
            {"_output_shape": out_shape, "_output_dtype": out_dtype},
            MemLoc.GM,
        ))
    return ops
