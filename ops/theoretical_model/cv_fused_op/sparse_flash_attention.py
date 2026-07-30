# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for SparseFlashAttention.

The public nine-input contract follows the operator interface, while the cost
DSL uses compact selected-K/V matrices so sparse cache reads can be accounted
for explicitly on AIC MTE2.
"""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

S1, S2, D1, D2, ACCESS_ROWS, LOAD_GROUPS, dtype = T.define_symbol(7)
ERR_PREFIX = "[TheoOp.SparseFlashAttention]"


def sparse_flash_attention(
    q: Tensor(shape=[S1, D1], dtype=dtype, mem_loc=MemLoc.GM),
    sparse_k: Tensor(shape=[D1, S2], dtype=dtype, mem_loc=MemLoc.GM),
    sparse_v: Tensor(shape=[S2, D2], dtype=dtype, mem_loc=MemLoc.GM),
    sparse_indices: Tensor(shape=[ACCESS_ROWS, S2], dtype=DType.INT32, mem_loc=MemLoc.GM),
    out: Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.GM),
):
    """SFA 理论 DSL：复用 FA 计算骨架，并标记 cube 侧稀疏搬入。"""
    sparse_k_l1 = Tensor(shape=[D1, S2], dtype=dtype, mem_loc=MemLoc.L1)
    sparse_v_l1 = Tensor(shape=[S2, D2], dtype=dtype, mem_loc=MemLoc.L1)
    qk_l0c = Tensor(shape=[S1, S2], dtype=DType.FP32, mem_loc=MemLoc.L0C)
    qk_ub = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.UB)
    reduce_result = Tensor(shape=[S1, 1], dtype=dtype, mem_loc=MemLoc.UB)
    out_l0c = Tensor(shape=[S1, D2], dtype=DType.FP32, mem_loc=MemLoc.L0C)

    T.TensorOp.sparse_cube_load(sparse_k_l1, sparse_k, config={"access_groups": LOAD_GROUPS + 0})
    T.TensorOp.gemm(qk_l0c, q, sparse_k_l1)
    T.TensorOp.mul(qk_ub, qk_l0c, qk_l0c)
    T.TensorOp.reduce_max(reduce_result, qk_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(qk_ub, reduce_result)
    T.TensorOp.sub(qk_ub, qk_ub, qk_ub)
    T.TensorOp.exp(qk_ub, qk_ub)
    T.TensorOp.reduce_sum(reduce_result, qk_ub, config={"reduce_axis": 1})
    T.TensorOp.broadcast(qk_ub, reduce_result)
    T.TensorOp.div(qk_ub, qk_ub, qk_ub)
    T.TensorOp.sparse_cube_load(sparse_v_l1, sparse_v, config={"access_groups": LOAD_GROUPS + 0})
    T.TensorOp.gemm(out_l0c, qk_ub, sparse_v_l1)
    T.TensorOp.store(out_l0c)


@op_registry.register(OpType.SparseFlashAttention, BackendType.THEO)
class TheoSparseFlashAttention(TheoreticalOperator):
    operator_dsl = sparse_flash_attention

    def _input_check(self):
        if self.op_input.input_dict:
            self._check_input_dict()
            return

        input_shapes = self.op_input.input_shapes
        if len(input_shapes) not in (4, 9):
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 4 or 9")
        if len(input_shapes) == 9:
            self._check_nine_inputs()
            return
        self._check_compact_inputs()

    def _check_input_dict(self) -> None:
        input_dict = self.op_input.input_dict
        if "tq" in input_dict:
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
        else:
            required_keys = {"s1", "d1", "input_dtype"}

        missing_keys = sorted(required_keys - input_dict.keys())
        if missing_keys:
            raise ValueError(f"{ERR_PREFIX}: missing required input_dict keys {missing_keys}")
        if "tq" not in input_dict and not any(
            key in input_dict for key in ("topk", "top_k", "sparse_size")
        ):
            raise ValueError(f"{ERR_PREFIX}: missing required input_dict key 'topk'/'top_k'/'sparse_size'")

    def _check_nine_inputs(self) -> None:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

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
            raise ValueError(f"{ERR_PREFIX}: key_cache and value_cache must be paged 4D tensors")
        if len(sparse_indices) != 3:
            raise ValueError(f"{ERR_PREFIX}: sparse_indices must be a 3D tensor")
        if len(block_table) != 2:
            raise ValueError(f"{ERR_PREFIX}: block_table must be a 2D tensor")
        if len(actual_seq_lengths_query) != 1 or len(actual_seq_lengths_kv) != 1:
            raise ValueError(f"{ERR_PREFIX}: actual sequence lengths must be 1D tensors")
        if len(query_rope) != 3 or len(key_rope) != 4:
            raise ValueError(f"{ERR_PREFIX}: rope tensors must be TND and paged 4D tensors")

        if q != out:
            raise ValueError(f"{ERR_PREFIX}: q and out shapes must be equal")
        if key_cache != value_cache:
            raise ValueError(f"{ERR_PREFIX}: key_cache and value_cache shapes must be equal")
        if key_cache[3] != q[2]:
            raise ValueError(f"{ERR_PREFIX}: cache D must equal q D")
        if sparse_indices[:2] != [q[0], key_cache[2]]:
            raise ValueError(f"{ERR_PREFIX}: sparse_indices shape must be [T, N2, top_k]")
        if sparse_indices[2] <= 0:
            raise ValueError(f"{ERR_PREFIX}: top_k must be positive")
        if block_table[0] != actual_seq_lengths_query[0] or block_table[0] != actual_seq_lengths_kv[0]:
            raise ValueError(
                f"{ERR_PREFIX}: block_table and actual sequence lengths batch sizes must be equal"
            )
        if query_rope[:2] != q[:2]:
            raise ValueError(f"{ERR_PREFIX}: query_rope T and N must equal q")
        if key_rope[:3] != key_cache[:3] or key_rope[3] != query_rope[2]:
            raise ValueError(f"{ERR_PREFIX}: key_rope shape must match paged KV and query_rope tail D")

        for index in (1, 2, 7, 8):
            if input_dtypes[index] != input_dtypes[0]:
                raise ValueError(f"{ERR_PREFIX}: q, KV cache, and rope dtypes must be equal")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must equal q dtype")

    def _check_compact_inputs(self) -> None:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) < 3 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")
        if input_dtypes[0] != input_dtypes[1] or input_dtypes[0] != input_dtypes[2]:
            raise ValueError(f"{ERR_PREFIX}: q/k/v dtype must be equal")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must match input dtype")

        q_shape, k_shape, v_shape, sparse_indices_shape = input_shapes
        if len(q_shape) != 2 or len(k_shape) != 2 or len(v_shape) != 2:
            raise ValueError(f"{ERR_PREFIX}: compact inputs must be 2D")
        if q_shape[1] != k_shape[0]:
            raise ValueError(f"{ERR_PREFIX}: q D must match sparse_k D")
        if k_shape[1] != v_shape[0]:
            raise ValueError(f"{ERR_PREFIX}: sparse K/V topk must match")
        if q_shape[0] != output_shapes[0][0] or v_shape[1] != output_shapes[0][1]:
            raise ValueError(f"{ERR_PREFIX}: output shape mismatch")
        if sparse_indices_shape[-1] != k_shape[1]:
            raise ValueError(f"{ERR_PREFIX}: sparse_indices topk must match sparse_k")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return self._dynamic_shape_from_input_dict()
        if len(self.op_input.input_shapes) == 9:
            return self._dynamic_shape_from_sfa_shapes()
        return self._dynamic_shape_from_compact_shapes()

    def _dynamic_shape_from_input_dict(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if "tq" in input_dict:
            token_num = int(input_dict["tq"])
            query_heads = int(input_dict["q_heads"])
            kv_heads = int(input_dict["kv_heads"])
            batch = int(input_dict["query_batch"])
            d1 = int(input_dict["d"])
            tail_dim = int(input_dict["tail_d"])
            d2 = d1
            topk = int(input_dict["top_k"])
            return {
                "S1": token_num * query_heads,
                "S2": topk,
                "D1": d1 + tail_dim,
                "D2": d2,
                "ACCESS_ROWS": token_num * kv_heads,
                "LOAD_GROUPS": self._get_sparse_load_groups(
                    input_dict, token_num, kv_heads, batch
                ),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        b = int(input_dict.get("b", 1))
        n1 = int(input_dict.get("n1", input_dict.get("n", 1)))
        n2 = int(input_dict.get("n2", input_dict.get("heads_kv", 1)))
        s1 = int(input_dict["s1"])
        topk = int(input_dict.get("topk", input_dict.get("top_k", input_dict.get("sparse_size"))))
        d1 = int(input_dict["d1"])
        tail_dim = int(input_dict.get("tail_dim", 0))
        d2 = int(input_dict.get("d2", d1))
        access_rows = int(input_dict.get("sparse_access_rows", b * s1 * n2))
        load_groups = self._get_sparse_load_groups(input_dict, b * s1, n2, b)

        return {
            "S1": b * s1 * n1,
            "S2": topk,
            "D1": d1 + tail_dim,
            "D2": d2,
            "ACCESS_ROWS": access_rows,
            "LOAD_GROUPS": load_groups,
            "dtype": DType.from_str(input_dict["input_dtype"]),
        }

    @staticmethod
    def _get_sparse_load_groups(
        input_dict: dict[str, Any], token_num: int, kv_heads: int, batch: int
    ) -> int:
        if "sparse_load_groups" in input_dict:
            return int(input_dict["sparse_load_groups"])
        if "sparse_access_groups" in input_dict:
            return int(input_dict["sparse_access_groups"])

        scope = input_dict.get("sparse_access_scope", input_dict.get("sparse_index_scope", "per_token"))
        if scope == "per_token":
            return token_num * kv_heads
        if scope == "per_s_block":
            block = int(input_dict.get("sparse_s_outer_tile", 1024))
            tokens_per_batch = math.ceil(token_num / max(1, batch))
            return batch * kv_heads * math.ceil(tokens_per_batch / block)
        if scope == "per_batch_head":
            return batch * kv_heads
        raise ValueError(f"[TheoOp.{TheoSparseFlashAttention.op_name}]: unsupported sparse_access_scope {scope}")

    def _dynamic_shape_from_sfa_shapes(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        q_shape = input_shapes[0]
        v_shape = input_shapes[2]
        sparse_indices_shape = input_shapes[3]

        token_num, query_heads, q_dim = q_shape
        topk = sparse_indices_shape[-1]
        kv_heads = input_shapes[1][2] if len(input_shapes[1]) > 2 else sparse_indices_shape[1]
        tail_dim = input_shapes[7][-1] if len(input_shapes[7]) > 0 else 0

        return {
            "S1": token_num * query_heads,
            "S2": topk,
            "D1": q_dim + tail_dim,
            "D2": v_shape[-1],
            "ACCESS_ROWS": token_num * kv_heads,
            # sparse_indices is [T, KV_N, TOP_K], so every (token, KV head)
            # row selects an independent sparse K/V group.
            "LOAD_GROUPS": math.prod(sparse_indices_shape[:-1]),
            "dtype": self.op_input.input_dtypes[0],
        }

    def _dynamic_shape_from_compact_shapes(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        q_shape, k_shape, v_shape, sparse_indices_shape = input_shapes

        return {
            "S1": q_shape[0],
            "S2": k_shape[1],
            "D1": q_shape[1],
            "D2": v_shape[1],
            "ACCESS_ROWS": math.prod(sparse_indices_shape[:-1]) if len(sparse_indices_shape) > 1 else q_shape[0],
            "LOAD_GROUPS": 1,
            "dtype": self.op_input.input_dtypes[0],
        }
