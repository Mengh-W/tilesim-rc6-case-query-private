"""MoeTokenPermuteGrad expansion: gather sorted gradients and reduce top-k."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


def _num_topk(node):
    kwargs = getattr(node, "kwargs", {}) or {}
    for name in ("num_topk", "numTopk", "top_k", "topK"):
        if name in kwargs:
            return int(kwargs[name])
    args = kwargs.get("_args") or ()
    if args:
        return int(args[0])
    attrs = getattr(node, "attrs", None) or {}
    for name in ("num_topk", "numTopk", "top_k", "topK"):
        if name in attrs:
            return int(attrs[name])
    return None


def _infer_view_shape(node, shape_expr, num_topk):
    out_shape = output_shape(node, fallback=shape_expr)
    in_shape = input_shape(node, 0, fallback=None)
    if out_shape is not None and len(out_shape) >= 2 and num_topk is not None:
        return (out_shape[0], num_topk, out_shape[1])
    if in_shape is not None and len(in_shape) >= 2 and num_topk not in (None, 0):
        return (in_shape[0] // num_topk, num_topk, in_shape[1])
    return None


@register_expansion("moe_token_permute_grad")
def expand_moe_token_permute_grad(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) < 2:
        raise ValueError("moe_token_permute_grad expects permuted_output_grad and sorted_indices")

    num_topk = _num_topk(node)
    in_shape = input_shape(node, 0, fallback=None)
    gathered_shape = in_shape
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    view_shape = _infer_view_shape(node, shape_expr, num_topk)

    gathered = f"{output}_sorted_grad"
    reshaped = f"{output}_sorted_grad_view"
    return [
        (
            TileOpCode.GATHER,
            gathered,
            [inputs[0], inputs[1]],
            {
                "axis": 0,
                "semantic": "permutedOutputGrad.indexSelect(0, sortedIndices)",
                "_output_shape": gathered_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ),
        (
            TileOpCode.VIEW,
            reshaped,
            [gathered],
            {
                "shape": view_shape,
                "semantic": "reshape(-1, numTopk, hiddenSize)",
                "_output_shape": view_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ),
        (
            TileOpCode.REDUCE_SUM,
            output,
            [reshaped],
            {
                "reduce_axis": 1,
                "keepdim": False,
                "semantic": "sum top-k gradients per original token",
                "_output_shape": out_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.UB,
        ),
    ]
