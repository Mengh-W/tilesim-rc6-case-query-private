# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for the six-input LightningIndexer kernel."""

from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

(
    TQ,
    Q_HEADS,
    KV_BLOCKS,
    KV_BLOCK_SIZE,
    KV_HEADS,
    D,
    TOP_K,
    BATCH,
    TABLE_COLS,
    Q_ROWS,
    GROUP_SIZE,
    CANDIDATES,
    OUT_ROWS,
    dtype,
    index_dtype,
) = T.define_symbol(15)
ERR_PREFIX = "[TheoOp.LightningIndexer]"


def lightning_indexer(
    q: Tensor(shape=[TQ, Q_HEADS, D], dtype=dtype, mem_loc=MemLoc.GM),
    index_kv: Tensor(
        shape=[KV_BLOCKS, KV_BLOCK_SIZE, KV_HEADS, D], dtype=dtype, mem_loc=MemLoc.GM
    ),
    weights: Tensor(shape=[TQ, Q_HEADS], dtype=dtype, mem_loc=MemLoc.GM),
    actual_seq_lengths_query: Tensor(
        shape=[BATCH], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    actual_seq_lengths_kv: Tensor(shape=[BATCH], dtype=index_dtype, mem_loc=MemLoc.GM),
    block_table: Tensor(
        shape=[BATCH, TABLE_COLS], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    out: Tensor(shape=[TQ, KV_HEADS, TOP_K], dtype=index_dtype, mem_loc=MemLoc.GM),
):
    """Score paged KV blocks, reduce Q-head groups, and select top-k indices.

    LightningIndexer scores the compressed/index representation once per paged
    KV block. Q heads sharing a KV head are weighted and reduced before the
    ranking step. The fixed TOP_K output is materialized from that ranking.
    """
    q_matrix = Tensor(shape=[Q_ROWS, D], dtype=dtype, mem_loc=MemLoc.GM)
    key_matrix = Tensor(shape=[D, CANDIDATES], dtype=dtype, mem_loc=MemLoc.GM)
    raw_scores = Tensor(shape=[Q_ROWS, CANDIDATES], dtype=dtype, mem_loc=MemLoc.L0C)

    grouped_scores = Tensor(
        shape=[TQ, KV_HEADS, GROUP_SIZE, CANDIDATES], dtype=dtype, mem_loc=MemLoc.UB
    )
    grouped_weights = Tensor(
        shape=[TQ, KV_HEADS, GROUP_SIZE, 1], dtype=dtype, mem_loc=MemLoc.UB
    )
    expanded_weights = Tensor(
        shape=[TQ, KV_HEADS, GROUP_SIZE, CANDIDATES], dtype=dtype, mem_loc=MemLoc.UB
    )
    weighted_scores = Tensor(
        shape=[TQ, KV_HEADS, GROUP_SIZE, CANDIDATES], dtype=dtype, mem_loc=MemLoc.UB
    )
    reduced_scores = Tensor(
        shape=[TQ, KV_HEADS, 1, CANDIDATES], dtype=dtype, mem_loc=MemLoc.UB
    )
    rank_scores = Tensor(shape=[OUT_ROWS, CANDIDATES], dtype=dtype, mem_loc=MemLoc.UB)
    sorted_scores = Tensor(shape=[OUT_ROWS, CANDIDATES], dtype=dtype, mem_loc=MemLoc.UB)
    sorted_indices = Tensor(
        shape=[OUT_ROWS, CANDIDATES], dtype=index_dtype, mem_loc=MemLoc.UB
    )

    actual_seq_lengths_query_ub = Tensor(
        shape=[BATCH], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    actual_seq_lengths_kv_ub = Tensor(
        shape=[BATCH], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    block_table_ub = Tensor(
        shape=[BATCH, TABLE_COLS], dtype=index_dtype, mem_loc=MemLoc.UB
    )

    # These layout nodes model the paged-cache walk and metadata reads. The
    # score domain is the compressed per-block index representation.
    T.TensorOp.as_strided(q_matrix, q)
    T.TensorOp.as_strided(key_matrix, index_kv)
    T.TensorOp.as_strided(grouped_weights, weights)
    T.TensorOp.as_strided(actual_seq_lengths_query_ub, actual_seq_lengths_query)
    T.TensorOp.as_strided(actual_seq_lengths_kv_ub, actual_seq_lengths_kv)
    T.TensorOp.as_strided(block_table_ub, block_table)

    T.TensorOp.gemm(raw_scores, q_matrix, key_matrix, config={})
    T.TensorOp.as_strided(grouped_scores, raw_scores)
    T.TensorOp.broadcast(expanded_weights, grouped_weights)
    T.TensorOp.mul(weighted_scores, grouped_scores, expanded_weights)
    T.TensorOp.reduce_sum(reduced_scores, weighted_scores, config={"reduce_axis": 2})
    T.TensorOp.as_strided(rank_scores, reduced_scores)
    T.TensorOp.bitsort(sorted_scores, rank_scores)
    T.TensorOp.sort_indices(sorted_indices, rank_scores)
    T.TensorOp.as_strided(out, sorted_indices)
    T.TensorOp.store(out)


@op_registry.register(OpType.LightningIndexer, BackendType.THEO)
class TheoLightningIndexer(TheoreticalOperator):
    operator_dsl = lightning_indexer

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {
                "tq",
                "q_heads",
                "kv_blocks",
                "kv_block_size",
                "kv_heads",
                "d",
                "top_k",
                "batch",
                "table_cols",
                "q_rows",
                "group_size",
                "candidates",
                "out_rows",
                "input_dtype",
                "index_dtype",
            }
            for key in required_keys:
                if key not in input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 6:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 6")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 6:
            raise ValueError(f"{ERR_PREFIX}: input dtypes len must be 6")
        if len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: output dtypes len must be 1")

        (
            q,
            index_kv,
            weights,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
            block_table,
        ) = input_shapes
        out = output_shapes[0]
        if len(q) != 3 or len(index_kv) != 4 or len(weights) != 2:
            raise ValueError(
                f"{ERR_PREFIX}: q, index_kv, and weights must be TND, paged 4D, and TN tensors"
            )
        if len(actual_seq_lengths_query) != 1 or len(actual_seq_lengths_kv) != 1:
            raise ValueError(
                f"{ERR_PREFIX}: actual sequence lengths must be 1D tensors"
            )
        if len(block_table) != 2:
            raise ValueError(f"{ERR_PREFIX}: block_table must be a 2D tensor")
        if len(out) != 3:
            raise ValueError(f"{ERR_PREFIX}: output must be a [T, N2, top_k] tensor")

        if weights != q[:2]:
            raise ValueError(f"{ERR_PREFIX}: weights shape must equal q [T, N1]")
        if index_kv[3] != q[2]:
            raise ValueError(f"{ERR_PREFIX}: index_kv D must equal q D")
        if q[1] % index_kv[2] != 0:
            raise ValueError(f"{ERR_PREFIX}: q N1 must be divisible by index_kv N2")
        if out[0] != q[0] or out[1] != index_kv[2]:
            raise ValueError(f"{ERR_PREFIX}: output shape must start with [T, N2]")
        if out[2] <= 0:
            raise ValueError(f"{ERR_PREFIX}: top_k must be positive")
        if (
            block_table[0] != actual_seq_lengths_query[0]
            or block_table[0] != actual_seq_lengths_kv[0]
        ):
            raise ValueError(
                f"{ERR_PREFIX}: block_table and actual sequence lengths batch sizes must be equal"
            )

        for index in (1, 2):
            if input_dtypes[index] != input_dtypes[0]:
                raise ValueError(
                    f"{ERR_PREFIX}: q, index_kv, and weights dtypes must be equal"
                )
        for index in (3, 4, 5):
            if input_dtypes[index] != DType.INT32:
                raise ValueError(f"{ERR_PREFIX}: metadata dtypes must be INT32")
        if output_dtypes[0] != DType.INT32:
            raise ValueError(f"{ERR_PREFIX}: output dtype must be INT32")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "TQ": int(input_dict["tq"]),
                "Q_HEADS": int(input_dict["q_heads"]),
                "KV_BLOCKS": int(input_dict["kv_blocks"]),
                "KV_BLOCK_SIZE": int(input_dict["kv_block_size"]),
                "KV_HEADS": int(input_dict["kv_heads"]),
                "D": int(input_dict["d"]),
                "TOP_K": int(input_dict["top_k"]),
                "BATCH": int(input_dict["batch"]),
                "TABLE_COLS": int(input_dict["table_cols"]),
                "Q_ROWS": int(input_dict["q_rows"]),
                "GROUP_SIZE": int(input_dict["group_size"]),
                "CANDIDATES": int(input_dict["candidates"]),
                "OUT_ROWS": int(input_dict["out_rows"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        q, index_kv, _, actual_seq_lengths_query, _, block_table = (
            self.op_input.input_shapes
        )
        out = self.op_input.output_shapes[0]

        return {
            "TQ": q[0],
            "Q_HEADS": q[1],
            "KV_BLOCKS": index_kv[0],
            "KV_BLOCK_SIZE": index_kv[1],
            "KV_HEADS": index_kv[2],
            "D": q[2],
            "TOP_K": out[2],
            "BATCH": actual_seq_lengths_query[0],
            "TABLE_COLS": block_table[1],
            "Q_ROWS": q[0] * q[1],
            "GROUP_SIZE": q[1] // index_kv[2],
            "CANDIDATES": index_kv[0],
            "OUT_ROWS": q[0] * index_kv[2],
            "dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[3],
        }
