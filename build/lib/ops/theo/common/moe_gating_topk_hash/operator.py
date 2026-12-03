# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import moe_gating_topk_hash


@op_registry.register(OpType.MoeGatingTopKHash, BackendType.THEO)
class TheoMoeGatingTopKHash(TheoreticalOperator):
    """DeepSeek V4 MoeGatingTopKHash hash 路径理论极限模型（移植自 master）。"""

    operator_dsl = moe_gating_topk_hash

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            required = [
                "num_tokens",
                "num_experts",
                "top_k",
                "input_dtype",
                "input_ids_dtype",
                "tid2eid_dtype",
            ]
            missing = [key for key in required if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.op_name}]: missing keys: {missing}")
            self._check_common(
                int(input_dict["num_tokens"]),
                int(input_dict["num_experts"]),
                int(input_dict["top_k"]),
                DType.from_str(input_dict["input_dtype"]),
                DType.from_str(input_dict["input_ids_dtype"]),
                DType.from_str(input_dict["tid2eid_dtype"]),
            )
            return

        shapes = self.op_input.input_shapes
        dtypes = self.op_input.input_dtypes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes

        if len(shapes) != 4 or len(dtypes) != 4:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected x, bias, input_ids and tid2eid")
        if shapes[1] != [] or dtypes[1] != DType.UNDEFINED:
            raise ValueError(f"[TheoOp.{self.op_name}]: current model only supports absent bias")
        if len(shapes[0]) != 2:
            raise ValueError(f"[TheoOp.{self.op_name}]: x must have shape [num_tokens, num_experts]")
        if shapes[2] != [shapes[0][0]]:
            raise ValueError(f"[TheoOp.{self.op_name}]: input_ids must have shape [num_tokens]")
        if len(shapes[3]) != 2:
            raise ValueError(f"[TheoOp.{self.op_name}]: tid2eid must be 2D")

        num_tokens, num_experts = shapes[0]
        top_k = shapes[3][1]
        self._check_common(num_tokens, num_experts, top_k, dtypes[0], dtypes[2], dtypes[3])

        if len(output_shapes) != 3 or len(output_dtypes) != 3:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected y, expert_idx and out outputs")
        if output_shapes[0] != [num_tokens, top_k] or output_dtypes[0] != DType.FP32:
            raise ValueError(f"[TheoOp.{self.op_name}]: y must be [num_tokens, top_k] FP32")
        if output_shapes[1] != [num_tokens, top_k] or output_dtypes[1] != DType.INT32:
            raise ValueError(f"[TheoOp.{self.op_name}]: expert_idx must be [num_tokens, top_k] INT32")
        if output_shapes[2] != [num_tokens, num_experts] or output_dtypes[2] != DType.FP32:
            raise ValueError(f"[TheoOp.{self.op_name}]: out must be [num_tokens, num_experts] FP32")

    @staticmethod
    def _check_common(
        num_tokens: int,
        num_experts: int,
        top_k: int,
        input_dtype: DType,
        input_ids_dtype: DType,
        tid2eid_dtype: DType,
    ):
        if num_tokens <= 0 or num_experts <= 0:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: token and expert counts must be positive")
        if top_k <= 0 or top_k > num_experts:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: top_k must be in [1, num_experts]")
        if input_dtype != DType.FP32:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: current DeepSeek V4 model requires FP32 x")
        if input_ids_dtype not in {DType.INT32, DType.INT64}:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: input_ids must be INT32 or INT64")
        if tid2eid_dtype not in {DType.INT32, DType.INT64}:
            raise ValueError("[TheoOp.TheoMoeGatingTopKHash]: tid2eid must be INT32 or INT64")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return {
                "ROW": int(input_dict["num_tokens"]),
                "COL": int(input_dict["num_experts"]),
                "TOP_K": int(input_dict["top_k"]),
                "input_ids_dtype": DType.from_str(input_dict["input_ids_dtype"]),
                "tid2eid_dtype": DType.from_str(input_dict["tid2eid_dtype"]),
            }

        return {
            "ROW": self.op_input.input_shapes[0][0],
            "COL": self.op_input.input_shapes[0][1],
            "TOP_K": self.op_input.input_shapes[3][1],
            "input_ids_dtype": self.op_input.input_dtypes[2],
            "tid2eid_dtype": self.op_input.input_dtypes[3],
        }
