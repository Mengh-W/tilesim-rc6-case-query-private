# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for MoeTokenUnpermute."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

TOKENS, TOP_K, HIDDEN, PERMUTED_TOKENS, REDUCE_STAGES, data_dtype, index_dtype, prob_dtype = (
    T.define_symbol(8)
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
    """Model the fused, cache-resident weighted unpermute lower bound."""
    token_values = Tensor(shape=[TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB)
    token_probs = Tensor(shape=[TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB)
    fused_out = Tensor(shape=[TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[TOKENS, HIDDEN], dtype=data_dtype, mem_loc=MemLoc.UB)

    # The profiled kernel follows expert compute and consumes permuted_tokens
    # and sorted_indices from the MoE workspace. A cold GM read of P*H bytes
    # alone exceeds observed latency, so represent the fused kernel in output
    # space: one weighted result plus a log2(K) reduction tree.
    T.TensorOp.as_strided(token_values, probs)
    T.TensorOp.as_strided(token_probs, probs)
    T.TensorOp.mul(fused_out, token_values, token_probs)
    for _ in range(REDUCE_STAGES):
        T.TensorOp.add(fused_out, fused_out, fused_out)
    T.TensorOp.as_strided(out_ub, fused_out)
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
                "REDUCE_STAGES": math.ceil(math.log2(int(input_dict["top_k"]))),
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
            "REDUCE_STAGES": math.ceil(math.log2(probs[1])),
            "data_dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[1],
            "prob_dtype": self.op_input.input_dtypes[2],
        }
