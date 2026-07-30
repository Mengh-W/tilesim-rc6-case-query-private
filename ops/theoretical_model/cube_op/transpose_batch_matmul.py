# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for TransposeBatchMatMul."""

from typing import Any

from core.common import BackendType, MemLoc, OpType, op_registry
from core.common.entity import DType
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

BATCH, M, K, N, input_dtype, output_dtype = T.define_symbol(6)
ERR_PREFIX = "[TheoOp.TransposeBatchMatMul]"


def transpose_batch_matmul(
    x1: Tensor(shape=[M, K], dtype=input_dtype, mem_loc=MemLoc.GM),
    x2: Tensor(shape=[K, N], dtype=input_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[M, BATCH, N], dtype=output_dtype, mem_loc=MemLoc.GM),
):
    """Run one GEMM per batch and write directly in transposed output layout."""
    out_l0c = Tensor(shape=[M, N], dtype=output_dtype, mem_loc=MemLoc.L0C)

    for _ in range(BATCH):
        T.TensorOp.gemm(out_l0c, x1, x2, config={})
        T.TensorOp.store(out_l0c)


@op_registry.register(OpType.TransposeBatchMatMul, BackendType.THEO)
class TheoTransposeBatchMatMul(TheoreticalOperator):
    operator_dsl = transpose_batch_matmul

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {
                "batch",
                "m",
                "k",
                "n",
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

        if len(input_shapes) != 2:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 2 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        x1, x2 = input_shapes
        out = output_shapes[0]
        if len(x1) != 3 or len(x2) != 3 or len(out) != 3:
            raise ValueError(f"{ERR_PREFIX}: inputs and output must be 3D")

        batch, m, k = x1
        batch_x2, k_x2, n = x2
        if batch != batch_x2:
            raise ValueError(f"{ERR_PREFIX}: batch dimensions must match")
        if k != k_x2:
            raise ValueError(f"{ERR_PREFIX}: K dimensions must match")
        if out != [m, batch, n]:
            raise ValueError(f"{ERR_PREFIX}: output shape must be [{m}, {batch}, {n}]")
        if input_dtypes[0] != input_dtypes[1]:
            raise ValueError(f"{ERR_PREFIX}: input dtypes must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "BATCH": int(input_dict["batch"]),
                "M": int(input_dict["m"]),
                "K": int(input_dict["k"]),
                "N": int(input_dict["n"]),
                "input_dtype": DType.from_str(input_dict["input_dtype"]),
                "output_dtype": DType.from_str(
                    input_dict.get("output_dtype", input_dict["input_dtype"])
                ),
            }

        x1, x2 = self.op_input.input_shapes
        return {
            "BATCH": x1[0],
            "M": x1[1],
            "K": x1[2],
            "N": x2[2],
            "input_dtype": self.op_input.input_dtypes[0],
            "output_dtype": self.op_input.output_dtypes[0],
        }
