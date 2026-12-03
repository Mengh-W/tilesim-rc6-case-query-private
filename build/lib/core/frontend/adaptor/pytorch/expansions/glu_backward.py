"""GLU backward expansion following ACLNN A2 decomposition."""

from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode
from .registry import register_expansion
from ._shape import input_shape, output_dtype, output_shape


def _dim(node, rank: int) -> int:
    kwargs = getattr(node, "kwargs", {}) or {}
    dim = kwargs.get("dim")
    if dim is None:
        args = kwargs.get("_args") or []
        dim = args[0] if args else -1
    return dim + rank if dim < 0 else dim


@register_expansion("glu_backward")
def expand_glu_backward(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) < 2:
        raise ValueError("glu_backward expects grad_output and self tensors")

    grad_out, self_input = inputs[0], inputs[1]
    self_shape = input_shape(node, 1, fallback=shape_expr)
    out_shape = output_shape(node, fallback=self_shape)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    input_dtypes = getattr(node, "input_dtypes", None) or []
    self_dtype = input_dtypes[1] if len(input_dtypes) > 1 else out_dtype
    grad_dtype = input_dtypes[0] if input_dtypes else out_dtype

    if self_shape is None:
        raise ValueError("glu_backward requires self shape for split modeling")

    axis = _dim(node, len(self_shape))
    if axis < 0 or axis >= len(self_shape):
        raise ValueError(f"glu_backward dim out of range: {axis} for rank {len(self_shape)}")
    if self_shape[axis] % 2 != 0:
        raise ValueError(f"glu_backward split dimension must be even, got {self_shape[axis]}")

    half_shape = list(self_shape)
    half_shape[axis] //= 2
    half_shape = tuple(half_shape)

    promote_fp16 = self_dtype == DType.FP16
    compute_dtype = DType.FP32 if promote_fp16 else self_dtype
    compute_self = "glu_backward_self_fp32" if promote_fp16 else self_input
    compute_grad = "glu_backward_grad_out_fp32" if promote_fp16 else grad_out
    concat_src = "glu_backward_concat_fp32" if promote_fp16 else output

    ops = []
    if promote_fp16:
        ops.extend([
            (TileOpCode.CAST, compute_self, [self_input],
             {"_output_shape": self_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
            (TileOpCode.CAST, compute_grad, [grad_out],
             {"_output_shape": half_shape, "_output_dtype": DType.FP32}, MemLoc.GM),
        ])

    ops.extend([
        (TileOpCode.VIEW, "glu_backward_a", [compute_self],
         {"axis": axis, "part": 0, "_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.VIEW, "glu_backward_b", [compute_self],
         {"axis": axis, "part": 1, "_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MULS, "glu_backward_neg_b", ["glu_backward_b"],
         {"scalar": -1, "_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.EXP, "glu_backward_exp_neg_b", ["glu_backward_neg_b"],
         {"_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ADDS, "glu_backward_sigmoid_den", ["glu_backward_exp_neg_b"],
         {"scalar": 1, "_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.DIVS, "glu_backward_sigmoid_b", ["glu_backward_sigmoid_den"],
         {"scalar": 1, "_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "glu_backward_grad_a", [compute_grad, "glu_backward_sigmoid_b"],
         {"_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "glu_backward_a_sigmoid_b", ["glu_backward_a", "glu_backward_sigmoid_b"],
         {"_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.SUB, "glu_backward_a_minus_a_sigmoid_b", ["glu_backward_a", "glu_backward_a_sigmoid_b"],
         {"_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.MUL, "glu_backward_grad_b", ["glu_backward_a_minus_a_sigmoid_b", "glu_backward_grad_a"],
         {"_output_shape": half_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
        (TileOpCode.ASSEMBLE, concat_src, ["glu_backward_grad_a", "glu_backward_grad_b"],
         {"axis": axis, "_output_shape": out_shape, "_output_dtype": compute_dtype}, MemLoc.GM),
    ])

    if promote_fp16:
        ops.append((
            TileOpCode.CAST,
            output,
            [concat_src],
            {"_output_shape": out_shape, "_output_dtype": out_dtype},
            MemLoc.GM,
        ))
    return ops
