# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import vllm_quant_lightning_indexer


@op_registry.register(OpType.VllmQuantLightningIndexer, BackendType.THEO)
class TheoVllmQuantLightningIndexer(TheoreticalOperator):
    """vLLM Quant Lightning Indexer 的 910B/A3 理论模型（移植自 master）。"""

    operator_dsl = vllm_quant_lightning_indexer

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            required = [
                "num_query_tokens",
                "num_key_tokens",
                "num_query_heads",
                "head_dim",
                "sparse_count",
                "batch_size",
                "block_table_size",
            ]
            missing = [key for key in required if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.op_name}]: missing keys: {missing}")
            self._check_common(
                int(input_dict["num_query_tokens"]),
                int(input_dict["num_key_tokens"]),
                int(input_dict["num_query_heads"]),
                int(input_dict["head_dim"]),
                int(input_dict["sparse_count"]),
                int(input_dict["batch_size"]),
                int(input_dict["block_table_size"]),
            )
            return

        shapes = self.op_input.input_shapes
        dtypes = self.op_input.input_dtypes
        outputs = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes
        if len(shapes) != 9 or len(dtypes) != 9:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected 9 inputs")
        if len(outputs) != 2 or len(output_dtypes) != 2:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected sparse_indices and sparse_values")

        query, key, weights, q_scale, k_scale, seq_q, seq_k, block_table, metadata = shapes
        if len(query) != 3 or len(key) != 4:
            raise ValueError(f"[TheoOp.{self.op_name}]: query must be TND and key must be PA_BSND")
        tq, nq, head_dim = query
        if key[2:] != [1, head_dim]:
            raise ValueError(f"[TheoOp.{self.op_name}]: key must have one head and the same head_dim")
        if weights != [tq, nq] or q_scale != [tq, nq]:
            raise ValueError(f"[TheoOp.{self.op_name}]: weights/query scale shape mismatch")
        if k_scale != key[:-1]:
            raise ValueError(f"[TheoOp.{self.op_name}]: key scale shape mismatch")
        if seq_q != seq_k or len(seq_q) != 1:
            raise ValueError(f"[TheoOp.{self.op_name}]: sequence length tensors must have shape [batch]")
        if len(block_table) != 2 or metadata != [1024]:
            raise ValueError(f"[TheoOp.{self.op_name}]: block_table/metadata shape mismatch")
        if outputs[1] != [0] or output_dtypes[1] != DType.FP32:
            raise ValueError(f"[TheoOp.{self.op_name}]: return_value=False requires sparse_values=[0] FP32")
        if len(outputs[0]) != 3 or outputs[0][:2] != [tq, 1]:
            raise ValueError(f"[TheoOp.{self.op_name}]: sparse_indices must be [T, 1, sparse_count]")
        sparse_count = outputs[0][2]
        if output_dtypes[0] != DType.INT32:
            raise ValueError(f"[TheoOp.{self.op_name}]: sparse_indices must be INT32")

        expected_dtypes = [
            DType.INT8, DType.INT8, DType.FP16, DType.FP16, DType.FP16,
            DType.INT32, DType.INT32, DType.INT32, DType.INT32,
        ]
        if dtypes != expected_dtypes:
            raise ValueError(f"[TheoOp.{self.op_name}]: unsupported 910B/A3 dtype combination")

        nominal_s2 = block_table[1] * key[1]
        self._check_common(tq, nominal_s2, nq, head_dim, sparse_count, seq_q[0], block_table[0] * block_table[1])

    @staticmethod
    def _check_common(tq: int, sk: int, nq: int, head_dim: int, top_k: int, batch: int, block_table_size: int):
        if min(tq, sk, nq, head_dim, top_k, batch, block_table_size) <= 0:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: all dimensions must be positive")
        if nq != 64 or head_dim != 128:
            raise ValueError("[TheoOp.TheoVllmQuantLightningIndexer]: current model requires NQ=64 and D=128")
        if top_k > 2048:
            raise ValueError(
                "[TheoOp.TheoVllmQuantLightningIndexer]: sparse_count must be <= 2048 (SPARSE_LIMIT on 910B/910_93)"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            tq = int(input_dict["num_query_tokens"])
            sk = int(input_dict["num_key_tokens"])
            nq = int(input_dict["num_query_heads"])
            d = int(input_dict["head_dim"])
            top_k = int(input_dict["sparse_count"])
            batch = int(input_dict["batch_size"])
            block_table_size = int(input_dict["block_table_size"])
            return {
                "TQ": tq,
                "TQN": tq * nq,
                "SK": sk,
                "NQ": nq,
                "D": d,
                "TOP_K": top_k,
                "BATCH": batch,
                "BLOCK_TABLE_SIZE": block_table_size,
            }

        query, key, _, _, _, seq_q, _, block_table, _ = self.op_input.input_shapes
        tq, nq, d = query
        sk = block_table[1] * key[1]
        return {
            "TQ": tq,
            "TQN": tq * nq,
            "SK": sk,
            "NQ": nq,
            "D": d,
            "TOP_K": self.op_input.output_shapes[0][2],
            "BATCH": seq_q[0],
            "BLOCK_TABLE_SIZE": block_table[0] * block_table[1],
        }
