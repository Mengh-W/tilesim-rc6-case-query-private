# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for UnpadFlashAttentionBF16NdKernel."""

import math
from typing import Any

from core.common import BackendType, MemLoc, OpType, op_registry
from core.common.entity import DType
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

Q_ROWS, KV_SEQ, HEAD_DIM, dtype = T.define_symbol(4)
ERR_PREFIX = "[TheoOp.UnpadFlashAttention]"


def unpad_flash_attention(
    q: Tensor(shape=[Q_ROWS, HEAD_DIM], dtype=dtype, mem_loc=MemLoc.GM),
    k: Tensor(shape=[HEAD_DIM, KV_SEQ], dtype=dtype, mem_loc=MemLoc.GM),
    v: Tensor(shape=[KV_SEQ, HEAD_DIM], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[Q_ROWS, HEAD_DIM], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Dense attention lower bound for the unpadded Q/K/V tensors."""
    scores_l0c = Tensor(shape=[Q_ROWS, KV_SEQ], dtype=dtype, mem_loc=MemLoc.L0C)
    scores_ub = Tensor(shape=[Q_ROWS, KV_SEQ], dtype=dtype, mem_loc=MemLoc.UB)
    row_max = Tensor(shape=[Q_ROWS, 1], dtype=dtype, mem_loc=MemLoc.UB)
    out_l0c = Tensor(shape=[Q_ROWS, HEAD_DIM], dtype=dtype, mem_loc=MemLoc.L0C)

    T.TensorOp.gemm(scores_l0c, q, k, config={})
    T.TensorOp.null_op(scores_ub, scores_l0c)
    T.TensorOp.reduce_max(row_max, scores_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(scores_ub, row_max)
    T.TensorOp.sub(scores_ub, scores_ub, scores_ub)
    T.TensorOp.exp(scores_ub, scores_ub)
    T.TensorOp.reduce_sum(row_max, scores_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(scores_ub, row_max)
    T.TensorOp.div(scores_ub, scores_ub, scores_ub)
    T.TensorOp.gemm(out_l0c, scores_ub, v, config={})
    T.TensorOp.store(out_l0c)


@op_registry.register(OpType.UnpadFlashAttentionMlaBF16NdKernel, BackendType.THEO)
class TheoUnpadFlashAttention(TheoreticalOperator):
    operator_dsl = unpad_flash_attention

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "q_rows",
                "kv_seq",
                "head_dim",
                "input_dtype",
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

        if len(input_shapes) != 12 or len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: requires 12 inputs and 1 output")
        if len(input_dtypes) != 12 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")
        if input_shapes[:3] != [output_shapes[0]] * 3:
            raise ValueError(f"{ERR_PREFIX}: Q, K, V, and output shapes must match")
        if len(input_shapes[0]) != 3:
            raise ValueError(f"{ERR_PREFIX}: Q, K, V must be 3D [T, H, D]")
        if any(math.prod(shape) != 1 for shape in input_shapes[3:]):
            raise ValueError(f"{ERR_PREFIX}: control inputs must be scalars")
        if input_dtypes[0] != input_dtypes[1] or input_dtypes[0] != input_dtypes[2]:
            raise ValueError(f"{ERR_PREFIX}: Q, K, and V dtypes must match")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must match Q")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "Q_ROWS": int(input_dict["q_rows"]),
                "KV_SEQ": int(input_dict["kv_seq"]),
                "HEAD_DIM": int(input_dict["head_dim"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        tokens, heads, head_dim = self.op_input.input_shapes[0]
        return {
            "Q_ROWS": tokens * heads,
            "KV_SEQ": tokens,
            "HEAD_DIM": head_dim,
            "dtype": self.op_input.input_dtypes[0],
        }
