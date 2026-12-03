# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import lightning_indexer

ERR_PREFIX = "[TheoOp.LightningIndexer]"


@op_registry.register(OpType.LightningIndexer, BackendType.THEO)
class TheoLightningIndexer(TheoreticalOperator):
    """LightningIndexer 六输入 kernel 的理论下界模型（移植自 master）。"""

    operator_dsl = lightning_indexer

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {
                "tq", "q_heads", "kv_blocks", "kv_block_size", "kv_heads",
                "d", "top_k", "batch", "table_cols", "q_rows", "group_size",
                "candidates", "out_rows", "input_dtype", "index_dtype",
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
            q, index_kv, weights, actual_seq_lengths_query,
            actual_seq_lengths_kv, block_table,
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
