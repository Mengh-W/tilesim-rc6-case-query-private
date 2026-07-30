# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for MoeTokenUnpermute."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

TOKENS, TOP_K, HIDDEN, PERMUTED_TOKENS, data_dtype, index_dtype, prob_dtype = (
    T.define_symbol(7)
)
ERR_PREFIX = "[TheoOp.MoeTokenUnpermute]"


def moe_token_unpermute(
    permuted_tokens: Tensor(
        shape=[PERMUTED_TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.GM
    ),
    sorted_indices: Tensor(
        shape=[PERMUTED_TOKENS], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    probs: Tensor(shape=[TOKENS, TOP_K], dtype=prob_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.GM),
):
    """Restore top-k token rows, apply routing probabilities, and sum them."""
    permuted_ub = Tensor(
        shape=[PERMUTED_TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB
    )
    indices_ub = Tensor(shape=[PERMUTED_TOKENS], dtype=index_dtype, mem_loc=MemLoc.UB)
    probs_ub = Tensor(shape=[TOKENS, TOP_K], dtype=prob_dtype, mem_loc=MemLoc.UB)
    probs_data = Tensor(shape=[TOKENS, TOP_K], dtype=data_dtype, mem_loc=MemLoc.UB)
    unpermuted = Tensor(
        shape=[TOKENS, TOP_K, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB
    )
    expanded_probs = Tensor(
        shape=[TOKENS, TOP_K, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB
    )
    weighted = Tensor(
        shape=[TOKENS, TOP_K, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB
    )
    reduced = Tensor(shape=[TOKENS, 1, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(permuted_ub, permuted_tokens)
    T.TensorOp.null_op(indices_ub, sorted_indices)
    T.TensorOp.null_op(probs_ub, probs)
    T.TensorOp.cast(probs_data, probs_ub)
    T.TensorOp.as_strided(unpermuted, permuted_ub)
    T.TensorOp.as_strided(expanded_probs, probs_data)
    T.TensorOp.mul(weighted, unpermuted, expanded_probs)
    T.TensorOp.reduce_sum(reduced, weighted, config={"reduce_axis": 1})
    T.TensorOp.as_strided(out_ub, reduced)
    T.TensorOp.store(out_ub)


@op_registry.register(OpType.MoeTokenUnpermute, BackendType.THEO)
class TheoMoeTokenUnpermute(TheoreticalOperator):
    operator_dsl = moe_token_unpermute

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "tokens",
                "top_k",
                "hidden",
                "permuted_tokens",
                "input_dtype",
                "index_dtype",
                "prob_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 3 or len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: requires 3 inputs and 1 output")
        if len(input_dtypes) != 3 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        permuted, sorted_indices, probs = input_shapes
        out = output_shapes[0]
        if (
            len(permuted) != 2
            or len(sorted_indices) != 1
            or len(probs) != 2
            or len(out) != 2
        ):
            raise ValueError(
                f"{ERR_PREFIX}: expected [N, H], [N], [T, K] inputs and [T, H] output"
            )
        if permuted[1] != out[1] or probs[0] != out[0]:
            raise ValueError(
                f"{ERR_PREFIX}: hidden size and token count must match output"
            )
        if permuted[0] != math.prod(probs) or sorted_indices[0] != permuted[0]:
            raise ValueError(f"{ERR_PREFIX}: permuted row count must equal T * K")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError(
                f"{ERR_PREFIX}: permuted token and output dtypes must match"
            )
        if input_dtypes[1] not in (DType.INT32, DType.INT64):
            raise ValueError(
                f"{ERR_PREFIX}: sorted_indices dtype must be INT32 or INT64"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "TOKENS": int(input_dict["tokens"]),
                "TOP_K": int(input_dict["top_k"]),
                "HIDDEN": int(input_dict["hidden"]),
                "PERMUTED_TOKENS": int(input_dict["permuted_tokens"]),
                "data_dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
                "prob_dtype": DType.from_str(input_dict["prob_dtype"]),
            }

        permuted, _, probs = self.op_input.input_shapes
        return {
            "TOKENS": probs[0],
            "TOP_K": probs[1],
            "HIDDEN": permuted[1],
            "PERMUTED_TOKENS": permuted[0],
            "data_dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[1],
            "prob_dtype": self.op_input.input_dtypes[2],
        }
