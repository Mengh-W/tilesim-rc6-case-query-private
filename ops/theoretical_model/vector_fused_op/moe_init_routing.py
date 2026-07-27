# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for MoeInitRoutingV3."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

ROWS, COLS, TOP_K, EXPANDED_ROWS, EXPERTS, x_dtype, index_dtype = T.define_symbol(7)
ERR_PREFIX = "[TheoOp.MoeInitRouting]"


def moe_init_routing(
    x: Tensor(shape=[ROWS, COLS], dtype=x_dtype, mem_loc=MemLoc.GM),
    expert_idx: Tensor(shape=[ROWS, TOP_K], dtype=index_dtype, mem_loc=MemLoc.GM),
    expanded_x_out: Tensor(
        shape=[EXPANDED_ROWS, COLS], dtype=x_dtype, mem_loc=MemLoc.GM
    ),
    expanded_row_idx_out: Tensor(
        shape=[EXPANDED_ROWS], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    expert_tokens_count_or_cumsum_out: Tensor(
        shape=[EXPERTS], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    expanded_expert_idx_out: Tensor(
        shape=[EXPANDED_ROWS], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
):
    """Expand tokens by top-k and materialize routing metadata.

    The expanded tensors are logical views of ``x`` and ``expert_idx``.  The
    materialized UB tensors account for the data movement and vector work of
    producing V3's four outputs.
    """
    expanded_x_view = Tensor(
        shape=[EXPANDED_ROWS, COLS], dtype=x_dtype, mem_loc=MemLoc.GM
    )
    expanded_expert_view = Tensor(
        shape=[EXPANDED_ROWS], dtype=index_dtype, mem_loc=MemLoc.GM
    )
    expanded_x_ub = Tensor(
        shape=[EXPANDED_ROWS, COLS], dtype=x_dtype, mem_loc=MemLoc.UB
    )
    expanded_expert_ub = Tensor(
        shape=[EXPANDED_ROWS], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    expanded_row_idx_ub = Tensor(
        shape=[EXPANDED_ROWS], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    expert_counts_ub = Tensor(shape=[EXPERTS], dtype=index_dtype, mem_loc=MemLoc.UB)
    row_start = Tensor(shape=[1], dtype=index_dtype, mem_loc=MemLoc.UB)
    row_end = Tensor(shape=[1], dtype=index_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.as_strided(expanded_x_view, x)
    T.TensorOp.as_strided(expanded_expert_view, expert_idx)
    T.TensorOp.null_op(expanded_x_ub, expanded_x_view)
    T.TensorOp.null_op(expanded_expert_ub, expanded_expert_view)
    T.TensorOp.range(expanded_row_idx_ub, row_start, row_end)
    T.TensorOp.as_strided(expert_counts_ub, expanded_expert_ub)

    T.TensorOp.tensor_move(expanded_x_out, expanded_x_ub)
    T.TensorOp.tensor_move(expanded_row_idx_out, expanded_row_idx_ub)
    T.TensorOp.tensor_move(expert_tokens_count_or_cumsum_out, expert_counts_ub)
    T.TensorOp.tensor_move(expanded_expert_idx_out, expanded_expert_ub)
    T.TensorOp.store(expanded_x_ub)
    T.TensorOp.store(expanded_row_idx_ub)
    T.TensorOp.store(expert_counts_ub)
    T.TensorOp.store(expanded_expert_ub)


@op_registry.register(OpType.MoeInitRouting, BackendType.THEO)
class TheoMoeInitRouting(TheoreticalOperator):
    operator_dsl = moe_init_routing

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "rows",
                "cols",
                "top_k",
                "experts",
                "input_dtype",
                "index_dtype",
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

        if len(input_shapes) != 2:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 2")
        if len(output_shapes) != 4:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 4")
        if len(input_dtypes) != 2 or len(output_dtypes) != 4:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        x, expert_idx = input_shapes
        expanded_x, expanded_row_idx, expert_count_or_cumsum, expanded_expert_idx = (
            output_shapes
        )
        if len(x) != 2 or len(expert_idx) != 2:
            raise ValueError(f"{ERR_PREFIX}: x and expertIdx must be 2D")

        rows, cols = x
        if expert_idx[0] != rows or expert_idx[1] <= 0:
            raise ValueError(f"{ERR_PREFIX}: expertIdx shape must be [rows, top_k]")
        expanded_rows = rows * expert_idx[1]
        if expanded_x != [expanded_rows, cols]:
            raise ValueError(
                f"{ERR_PREFIX}: expandedXOut shape must be [{expanded_rows}, {cols}]"
            )
        if expanded_row_idx != [expanded_rows]:
            raise ValueError(
                f"{ERR_PREFIX}: expandedRowIdxOut shape must be [{expanded_rows}]"
            )
        if expanded_expert_idx != [expanded_rows]:
            raise ValueError(
                f"{ERR_PREFIX}: expandedExpertIdxOut shape must be [{expanded_rows}]"
            )
        if len(expert_count_or_cumsum) != 1 or expert_count_or_cumsum[0] <= 0:
            raise ValueError(
                f"{ERR_PREFIX}: expertTokensCountOrCumsumOut must be a non-empty 1D tensor"
            )

        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: expandedXOut dtype must match x dtype")
        if input_dtypes[1] not in (DType.INT32, DType.INT64):
            raise ValueError(f"{ERR_PREFIX}: expertIdx dtype must be INT32 or INT64")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROWS": int(input_dict["rows"]),
                "COLS": int(input_dict["cols"]),
                "TOP_K": int(input_dict["top_k"]),
                "EXPERTS": int(input_dict["experts"]),
                "x_dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        x, expert_idx = self.op_input.input_shapes
        return {
            "ROWS": x[0],
            "COLS": x[1],
            "TOP_K": expert_idx[1],
            "EXPANDED_ROWS": math.prod(expert_idx),
            "EXPERTS": self.op_input.output_shapes[2][0],
            "x_dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[1],
        }
