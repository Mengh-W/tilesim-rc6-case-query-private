"""MoeTokenUnpermute expansion: gather, optional probability scale, reduce top-k."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


def _has_probs(inputs):
    if len(inputs) < 3:
        return False
    return inputs[2] not in (None, "None", "none", "nullptr")


def _topk(node, out_shape, has_probs):
    probs_shape = input_shape(node, 2, fallback=None) if has_probs else None
    if probs_shape is not None and len(probs_shape) >= 2:
        return probs_shape[1]
    sorted_shape = input_shape(node, 1, fallback=None)
    if sorted_shape is not None and out_shape is not None and out_shape[0] not in (None, 0):
        return sorted_shape[0] // out_shape[0]
    in_shape = input_shape(node, 0, fallback=None)
    if in_shape is not None and out_shape is not None and out_shape[0] not in (None, 0):
        return in_shape[0] // out_shape[0]
    return None if has_probs else 1


def _gather_shape(node, out_shape, topk):
    sorted_shape = input_shape(node, 1, fallback=None)
    in_shape = input_shape(node, 0, fallback=None)
    if sorted_shape is not None and in_shape is not None and len(in_shape) >= 2:
        return (sorted_shape[0], in_shape[1])
    if out_shape is not None and len(out_shape) >= 2 and topk is not None:
        return (out_shape[0] * topk, out_shape[1])
    return in_shape


@register_expansion("moe_token_unpermute")
def expand_moe_token_unpermute(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) < 2:
        raise ValueError("moe_token_unpermute expects permuted_tokens and sorted_indices")

    has_probs = _has_probs(inputs)
    out_shape = output_shape(node, fallback=shape_expr)
    out_dtype = output_dtype(node, fallback=dtype_expr)
    topk = _topk(node, out_shape, has_probs)
    gathered_shape = _gather_shape(node, out_shape, topk)
    view_shape = None
    if out_shape is not None and len(out_shape) >= 2 and topk is not None:
        view_shape = (out_shape[0], topk, out_shape[1])

    gathered = f"{output}_gathered"
    viewed = f"{output}_view"
    ops = [
        (
            TileOpCode.GATHER,
            gathered,
            [inputs[0], inputs[1]],
            {
                "axis": 0,
                "semantic": "permutedTokens.index_select(0, sortedIndices)",
                "_output_shape": gathered_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ),
        (
            TileOpCode.VIEW,
            viewed,
            [gathered],
            {
                "shape": view_shape,
                "semantic": "reshape(-1, topK, hiddenSize)",
                "_output_shape": view_shape,
                "_output_dtype": out_dtype,
            },
            MemLoc.GM,
        ),
    ]

    reduce_input = viewed
    if has_probs:
        probs_bc = f"{output}_probs_bc"
        scaled = f"{output}_weighted"
        ops.extend([
            (
                TileOpCode.BROADCAST,
                probs_bc,
                [inputs[2]],
                {
                    "broadcast_shape": view_shape,
                    "semantic": "probs.unsqueeze(-1)",
                    "_output_shape": view_shape,
                    "_output_dtype": out_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.MUL,
                scaled,
                [viewed, probs_bc],
                {
                    "semantic": "permuted token contribution * probability",
                    "_output_shape": view_shape,
                    "_output_dtype": out_dtype,
                },
                MemLoc.GM,
            ),
        ])
        reduce_input = scaled

    ops.append((
        TileOpCode.REDUCE_SUM,
        output,
        [reduce_input],
        {
            "reduce_axis": 1,
            "keepdim": False,
            "semantic": "sum top-k contributions per original token",
            "_output_shape": out_shape,
            "_output_dtype": out_dtype,
        },
        MemLoc.UB,
    ))
    return ops
