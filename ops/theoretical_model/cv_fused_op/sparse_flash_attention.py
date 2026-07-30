# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for the nine-input SparseFlashAttention kernel."""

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
    TAIL_D,
    TOP_K,
    BLOCK_TABLE_ROWS,
    BLOCK_TABLE_COLS,
    QUERY_BATCH,
    KV_BATCH,
    dtype,
    index_dtype,
) = T.define_symbol(14)
ERR_PREFIX = "[TheoOp.SparseFlashAttention]"


def sparse_flash_attention(
    q: Tensor(shape=[TQ, Q_HEADS, D], dtype=dtype, mem_loc=MemLoc.GM),
    key_cache: Tensor(
        shape=[KV_BLOCKS, KV_BLOCK_SIZE, KV_HEADS, D], dtype=dtype, mem_loc=MemLoc.GM
    ),
    value_cache: Tensor(
        shape=[KV_BLOCKS, KV_BLOCK_SIZE, KV_HEADS, D], dtype=dtype, mem_loc=MemLoc.GM
    ),
    sparse_indices: Tensor(
        shape=[TQ, KV_HEADS, TOP_K], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    block_table: Tensor(
        shape=[BLOCK_TABLE_ROWS, BLOCK_TABLE_COLS], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    actual_seq_lengths_query: Tensor(
        shape=[QUERY_BATCH], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    actual_seq_lengths_kv: Tensor(
        shape=[KV_BATCH], dtype=index_dtype, mem_loc=MemLoc.GM
    ),
    query_rope: Tensor(shape=[TQ, Q_HEADS, TAIL_D], dtype=dtype, mem_loc=MemLoc.GM),
    key_rope: Tensor(
        shape=[KV_BLOCKS, KV_BLOCK_SIZE, KV_HEADS, TAIL_D],
        dtype=dtype,
        mem_loc=MemLoc.GM,
    ),
    out: Tensor(shape=[TQ, Q_HEADS, D], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Sparse attention over the TOP_K KV tokens selected by sparse_indices.

    The cache tensors remain in their paged layout at the API boundary. The
    as_strided nodes model the indexed gather into dense matrices used by the
    two cube stages; therefore the cube work scales with TOP_K, not with the
    full paged-KV capacity.
    """
    rows = TQ * Q_HEADS
    index_rows = TQ * KV_HEADS

    q_matrix = Tensor(shape=[rows, D], dtype=dtype, mem_loc=MemLoc.GM)
    q_rope_matrix = Tensor(shape=[rows, TAIL_D], dtype=dtype, mem_loc=MemLoc.GM)
    sparse_indices_ub = Tensor(
        shape=[index_rows, TOP_K], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    block_table_ub = Tensor(
        shape=[BLOCK_TABLE_ROWS, BLOCK_TABLE_COLS], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    actual_seq_lengths_query_ub = Tensor(
        shape=[QUERY_BATCH], dtype=index_dtype, mem_loc=MemLoc.UB
    )
    actual_seq_lengths_kv_ub = Tensor(
        shape=[KV_BATCH], dtype=index_dtype, mem_loc=MemLoc.UB
    )

    selected_k = Tensor(shape=[D, TOP_K], dtype=dtype, mem_loc=MemLoc.GM)
    selected_v = Tensor(shape=[TOP_K, D], dtype=dtype, mem_loc=MemLoc.GM)
    selected_k_rope = Tensor(shape=[TAIL_D, TOP_K], dtype=dtype, mem_loc=MemLoc.GM)

    qk_main_l0c = Tensor(shape=[rows, TOP_K], dtype=dtype, mem_loc=MemLoc.L0C)
    qk_rope_l0c = Tensor(shape=[rows, TOP_K], dtype=dtype, mem_loc=MemLoc.L0C)
    scores = Tensor(shape=[rows, TOP_K], dtype=dtype, mem_loc=MemLoc.UB)
    row_max = Tensor(shape=[rows, 1], dtype=dtype, mem_loc=MemLoc.UB)
    row_max_expanded = Tensor(shape=[rows, TOP_K], dtype=dtype, mem_loc=MemLoc.UB)
    row_sum = Tensor(shape=[rows, 1], dtype=dtype, mem_loc=MemLoc.UB)
    row_sum_expanded = Tensor(shape=[rows, TOP_K], dtype=dtype, mem_loc=MemLoc.UB)
    out_l0c = Tensor(shape=[rows, D], dtype=dtype, mem_loc=MemLoc.L0C)

    # Metadata reads and paged-cache gathers are represented explicitly even
    # though the current theoretical backend assigns these layout ops no ALU cost.
    T.TensorOp.as_strided(q_matrix, q)
    T.TensorOp.as_strided(q_rope_matrix, query_rope)
    T.TensorOp.as_strided(sparse_indices_ub, sparse_indices)
    T.TensorOp.as_strided(block_table_ub, block_table)
    T.TensorOp.as_strided(actual_seq_lengths_query_ub, actual_seq_lengths_query)
    T.TensorOp.as_strided(actual_seq_lengths_kv_ub, actual_seq_lengths_kv)
    T.TensorOp.as_strided(selected_k, key_cache)
    T.TensorOp.as_strided(selected_v, value_cache)
    T.TensorOp.as_strided(selected_k_rope, key_rope)

    T.TensorOp.gemm(qk_main_l0c, q_matrix, selected_k, config={})
    T.TensorOp.gemm(qk_rope_l0c, q_rope_matrix, selected_k_rope, config={})
    T.TensorOp.add(scores, qk_main_l0c, qk_rope_l0c)
    T.TensorOp.reduce_max(row_max, scores, config={"reduce_axis": 1})
    T.TensorOp.broadcast(row_max_expanded, row_max)
    T.TensorOp.sub(scores, scores, row_max_expanded)
    T.TensorOp.exp(scores, scores)
    T.TensorOp.reduce_sum(row_sum, scores, config={"reduce_axis": 1})
    T.TensorOp.broadcast(row_sum_expanded, row_sum)
    T.TensorOp.div(scores, scores, row_sum_expanded)
    T.TensorOp.gemm(out_l0c, scores, selected_v, config={})
    T.TensorOp.store(out_l0c)


@op_registry.register(OpType.SparseFlashAttention, BackendType.THEO)
class TheoSparseFlashAttention(TheoreticalOperator):
    operator_dsl = sparse_flash_attention

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "tq",
                "q_heads",
                "kv_blocks",
                "kv_block_size",
                "kv_heads",
                "d",
                "tail_d",
                "top_k",
                "block_table_rows",
                "block_table_cols",
                "query_batch",
                "kv_batch",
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

        if len(input_shapes) != 9:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 9")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 9:
            raise ValueError(f"{ERR_PREFIX}: input dtypes len must be 9")
        if len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: output dtypes len must be 1")

        (
            q,
            key_cache,
            value_cache,
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
        ) = input_shapes[:7]
        query_rope, key_rope = input_shapes[7:9]
        out = output_shapes[0]
        if len(q) != 3 or len(out) != 3:
            raise ValueError(f"{ERR_PREFIX}: q and out must be TND tensors")
        if len(key_cache) != 4 or len(value_cache) != 4:
            raise ValueError(
                f"{ERR_PREFIX}: key_cache and value_cache must be paged 4D tensors"
            )
        if len(sparse_indices) != 3:
            raise ValueError(f"{ERR_PREFIX}: sparse_indices must be a 3D tensor")
        if len(block_table) != 2:
            raise ValueError(f"{ERR_PREFIX}: block_table must be a 2D tensor")
        if len(actual_seq_lengths_query) != 1 or len(actual_seq_lengths_kv) != 1:
            raise ValueError(
                f"{ERR_PREFIX}: actual sequence lengths must be 1D tensors"
            )
        if len(query_rope) != 3 or len(key_rope) != 4:
            raise ValueError(
                f"{ERR_PREFIX}: rope tensors must be TND and paged 4D tensors"
            )

        if q != out:
            raise ValueError(f"{ERR_PREFIX}: q and out shapes must be equal")
        if key_cache != value_cache:
            raise ValueError(
                f"{ERR_PREFIX}: key_cache and value_cache shapes must be equal"
            )
        if key_cache[3] != q[2]:
            raise ValueError(f"{ERR_PREFIX}: cache D must equal q D")
        if sparse_indices[0] != q[0] or sparse_indices[1] != key_cache[2]:
            raise ValueError(
                f"{ERR_PREFIX}: sparse_indices shape must be [T, N2, top_k]"
            )
        if sparse_indices[2] <= 0:
            raise ValueError(f"{ERR_PREFIX}: top_k must be positive")
        if (
            block_table[0] != actual_seq_lengths_query[0]
            or block_table[0] != actual_seq_lengths_kv[0]
        ):
            raise ValueError(
                f"{ERR_PREFIX}: block_table and actual sequence lengths batch sizes must be equal"
            )
        if query_rope[:2] != q[:2]:
            raise ValueError(f"{ERR_PREFIX}: query_rope T and N must equal q")
        if key_rope[:3] != key_cache[:3] or key_rope[3] != query_rope[2]:
            raise ValueError(
                f"{ERR_PREFIX}: key_rope shape must match paged KV and query_rope tail D"
            )

        for index in (1, 2, 7, 8):
            if input_dtypes[index] != input_dtypes[0]:
                raise ValueError(
                    f"{ERR_PREFIX}: q, KV cache, and rope dtypes must be equal"
                )
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must equal q dtype")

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
                "TAIL_D": int(input_dict["tail_d"]),
                "TOP_K": int(input_dict["top_k"]),
                "BLOCK_TABLE_ROWS": int(input_dict["block_table_rows"]),
                "BLOCK_TABLE_COLS": int(input_dict["block_table_cols"]),
                "QUERY_BATCH": int(input_dict["query_batch"]),
                "KV_BATCH": int(input_dict["kv_batch"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        (
            q,
            key_cache,
            _,
            sparse_indices,
            block_table,
            actual_seq_lengths_query,
            actual_seq_lengths_kv,
        ) = input_shapes[:7]
        query_rope = input_shapes[7]

        return {
            "TQ": q[0],
            "Q_HEADS": q[1],
            "KV_BLOCKS": key_cache[0],
            "KV_BLOCK_SIZE": key_cache[1],
            "KV_HEADS": key_cache[2],
            "D": q[2],
            "TAIL_D": query_rope[2],
            "TOP_K": sparse_indices[2],
            "BLOCK_TABLE_ROWS": block_table[0],
            "BLOCK_TABLE_COLS": block_table[1],
            "QUERY_BATCH": actual_seq_lengths_query[0],
            "KV_BATCH": actual_seq_lengths_kv[0],
            "dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[3],
        }
