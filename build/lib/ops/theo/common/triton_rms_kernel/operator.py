# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import triton_rms_kernel


@op_registry.register(OpType.TritonRmsKernel, BackendType.THEO)
class TheoTritonRmsKernel(TheoreticalOperator):
    """DeepSeek triton_q_rms 理论极限模型（移植自 master vector_fused_op/triton_rms_kernel.py）。"""

    operator_dsl = triton_rms_kernel

    def _input_check(self):
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            required = ["num_tokens", "num_heads", "dim", "input_dtype"]
            missing = [key for key in required if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.op_name}]: missing keys: {missing}")
            self._check_common(
                int(input_dict["num_tokens"]),
                int(input_dict["num_heads"]),
                int(input_dict["dim"]),
                DType.from_str(input_dict["input_dtype"]),
            )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        if len(input_shapes) != 1 or len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{self.op_name}]: expected one input and one output")
        if len(input_dtypes) != 1 or len(output_dtypes) != 1:
            raise ValueError(f"[TheoOp.{self.op_name}]: dtype count mismatch")
        if len(input_shapes[0]) not in {2, 3}:
            raise ValueError(
                f"[TheoOp.{self.op_name}]: q must have shape [rows, dim] or [tokens, heads, dim]"
            )
        if output_shapes[0] != input_shapes[0]:
            raise ValueError(f"[TheoOp.{self.op_name}]: output shape must match q")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"[TheoOp.{self.op_name}]: output dtype must match q")
        if len(input_shapes[0]) == 2:
            rows, dim = input_shapes[0]
            self._check_common(rows, 1, dim, input_dtypes[0])
        else:
            self._check_common(*input_shapes[0], input_dtypes[0])

    @staticmethod
    def _check_common(num_tokens: int, num_heads: int, dim: int, dtype: DType):
        if num_tokens <= 0 or num_heads <= 0 or dim <= 0:
            raise ValueError("[TheoOp.TheoTritonRmsKernel]: dimensions must be positive")
        if dim > 2048:
            raise ValueError("[TheoOp.TheoTritonRmsKernel]: dim must not exceed 2048")
        if dtype not in {DType.FP16, DType.BF16, DType.FP32}:
            raise ValueError("[TheoOp.TheoTritonRmsKernel]: only FP16, BF16 and FP32 are supported")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, "input_dict", None)
        if input_dict:
            return {
                "ROW": int(input_dict["num_tokens"]) * int(input_dict["num_heads"]),
                "DIM": int(input_dict["dim"]),
                "input_dtype": DType.from_str(input_dict["input_dtype"]),
            }

        shape = self.op_input.input_shapes[0]
        if len(shape) == 2:
            row, dim = shape
        else:
            row, dim = shape[0] * shape[1], shape[2]
        return {
            "ROW": row,
            "DIM": dim,
            "input_dtype": self.op_input.input_dtypes[0],
        }
