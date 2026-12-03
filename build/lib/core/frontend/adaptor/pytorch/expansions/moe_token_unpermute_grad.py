"""MoeTokenUnpermuteGrad expansion with optional probs gradient branch."""

from core.common.entity import MemLoc
from core.common.tile_op_enum import TileOpCode
from ._shape import input_shape, output_dtype, output_shape
from .registry import register_expansion


def _has_probs(inputs):
    if len(inputs) < 4:
        return False
    return inputs[3] not in (None, "None", "none", "nullptr")


def _output_names(node, output):
    names = getattr(node, "outputs", None) or []
    if len(names) >= 2:
        return names[0], names[1]
    return output, f"{output}_probs_grad"


def _topk(node, has_probs):
    probs_shape = input_shape(node, 3, fallback=None) if has_probs else None
    if probs_shape is not None and len(probs_shape) >= 2:
        return probs_shape[1]
    grad_shape = input_shape(node, 1, fallback=None)
    sorted_shape = input_shape(node, 2, fallback=None)
    if grad_shape is not None and sorted_shape is not None and grad_shape[0] not in (None, 0):
        return sorted_shape[0] // grad_shape[0]
    return None if has_probs else 1


@register_expansion("moe_token_unpermute_grad")
def expand_moe_token_unpermute_grad(node, inputs, output, dtype_expr, shape_expr) -> list:
    if len(inputs) < 3:
        raise ValueError(
            "moe_token_unpermute_grad expects permuted_tokens, unpermuted_tokens_grad, and sorted_indices"
        )

    has_probs = _has_probs(inputs)
    permuted_tokens, unpermuted_grad, sorted_indices = inputs[:3]
    probs = inputs[3] if has_probs else None
    permuted_grad_out, probs_grad_out = _output_names(node, output)
    topk = _topk(node, has_probs)

    input_shape0 = input_shape(node, 0, fallback=None)
    grad_shape = input_shape(node, 1, fallback=None)
    sorted_shape = input_shape(node, 2, fallback=None)
    probs_shape = input_shape(node, 3, fallback=None) if has_probs else None
    output_shapes = getattr(node, "output_shapes", []) or []
    output_dtypes = getattr(node, "output_dtypes", []) or []
    permuted_grad_shape = (
        tuple(output_shapes[0]) if output_shapes else
        (sorted_shape[0], grad_shape[1]) if sorted_shape is not None and grad_shape is not None and len(grad_shape) >= 2
        else output_shape(node, fallback=shape_expr)
    )
    permuted_grad_dtype = output_dtypes[0] if output_dtypes else output_dtype(node, fallback=dtype_expr)
    probs_grad_shape = tuple(output_shapes[1]) if len(output_shapes) > 1 else probs_shape
    probs_grad_dtype = output_dtypes[1] if len(output_dtypes) > 1 else output_dtype(node, fallback=dtype_expr)

    if grad_shape is not None and len(grad_shape) >= 2 and topk is not None:
        expanded_grad_shape = (grad_shape[0], topk, grad_shape[1])
        flat_grad_shape = (grad_shape[0] * topk, grad_shape[1])
    else:
        expanded_grad_shape = None
        flat_grad_shape = permuted_grad_shape

    zero = f"{permuted_grad_out}_zero"
    ops = [(
        TileOpCode.VEC_DUP,
        zero,
        [],
        {"scalar": 0.0, "_output_shape": permuted_grad_shape, "_output_dtype": permuted_grad_dtype},
        MemLoc.GM,
    )]

    scatter_source = unpermuted_grad
    if has_probs:
        grad_bc = f"{permuted_grad_out}_grad_bc"
        probs_bc = f"{permuted_grad_out}_probs_bc"
        weighted = f"{permuted_grad_out}_weighted"
        flat = f"{permuted_grad_out}_flat"
        ops.extend([
            (
                TileOpCode.BROADCAST,
                grad_bc,
                [unpermuted_grad],
                {
                    "broadcast_shape": expanded_grad_shape,
                    "semantic": "unpermutedTokensGrad.unsqueeze(1)",
                    "_output_shape": expanded_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.BROADCAST,
                probs_bc,
                [probs],
                {
                    "broadcast_shape": expanded_grad_shape,
                    "semantic": "probs.unsqueeze(-1)",
                    "_output_shape": expanded_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.MUL,
                weighted,
                [grad_bc, probs_bc],
                {
                    "semantic": "unpermutedTokensGrad.unsqueeze(1) * probs.unsqueeze(-1)",
                    "_output_shape": expanded_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.VIEW,
                flat,
                [weighted],
                {
                    "shape": flat_grad_shape,
                    "semantic": "reshape(-1, hiddenSize)",
                    "_output_shape": flat_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
        ])
        scatter_source = flat

    ops.append((
        TileOpCode.INDEX_PUT,
        permuted_grad_out,
        [zero, scatter_source, sorted_indices],
        {
            "accumulate": False,
            "dim": 0,
            "scatter_mode": "moe_token_unpermute_grad",
            "semantic": "permutedTokensGradOut[sortedIndices] = contribution",
            "_output_shape": permuted_grad_shape,
            "_output_dtype": permuted_grad_dtype,
        },
        MemLoc.GM,
    ))

    if has_probs:
        gathered = f"{probs_grad_out}_gathered_tokens"
        viewed = f"{probs_grad_out}_tokens_view"
        grad_bc = f"{probs_grad_out}_grad_bc"
        prod = f"{probs_grad_out}_prod"
        ops.extend([
            (
                TileOpCode.GATHER,
                gathered,
                [permuted_tokens, sorted_indices],
                {
                    "axis": 0,
                    "semantic": "permutedTokens.index_select(0, sortedIndices)",
                    "_output_shape": flat_grad_shape if flat_grad_shape is not None else input_shape0,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.VIEW,
                viewed,
                [gathered],
                {
                    "shape": expanded_grad_shape,
                    "semantic": "reshape(-1, topK, hiddenSize)",
                    "_output_shape": expanded_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.BROADCAST,
                grad_bc,
                [unpermuted_grad],
                {
                    "broadcast_shape": expanded_grad_shape,
                    "semantic": "unpermutedTokensGrad.unsqueeze(1)",
                    "_output_shape": expanded_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.MUL,
                prod,
                [grad_bc, viewed],
                {
                    "semantic": "unpermutedTokensGrad.unsqueeze(1) * gathered permutedTokens",
                    "_output_shape": expanded_grad_shape,
                    "_output_dtype": permuted_grad_dtype,
                },
                MemLoc.GM,
            ),
            (
                TileOpCode.REDUCE_SUM,
                probs_grad_out,
                [prod],
                {
                    "reduce_axis": 2,
                    "keepdim": False,
                    "semantic": "sum hidden dimension for probsGradOut",
                    "_output_shape": probs_grad_shape,
                    "_output_dtype": probs_grad_dtype,
                },
                MemLoc.UB,
            ),
        ])
    return ops
