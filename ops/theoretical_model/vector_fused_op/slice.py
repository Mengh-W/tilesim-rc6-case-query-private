# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical model for SliceAiCore kernels."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

INPUT_ELEMENTS, OUTPUT_ELEMENTS, RANK, dtype, index_dtype = T.define_symbol(5)
ERR_PREFIX = "[TheoOp.Slice]"


def slice_op(
    data: Tensor(shape=[INPUT_ELEMENTS], dtype=dtype, mem_loc=MemLoc.GM),
    start: Tensor(shape=[RANK], dtype=index_dtype, mem_loc=MemLoc.GM),
    size: Tensor(shape=[RANK], dtype=index_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[OUTPUT_ELEMENTS], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Materialize a contiguous slice described by runtime start and size."""
    output_ub = Tensor(shape=[OUTPUT_ELEMENTS], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.strided_slice(output_ub, data)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.Slice, BackendType.THEO)
class TheoSlice(TheoreticalOperator):
    operator_dsl = slice_op

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "total_elements",
                "output_elements",
                "rank",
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

        if len(input_shapes) != 3:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 3 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        data, start, size = input_shapes
        out = output_shapes[0]
        if not data or not out:
            raise ValueError(f"{ERR_PREFIX}: data input and output must not be empty")
        if len(start) != 1 or len(size) != 1:
            raise ValueError(f"{ERR_PREFIX}: start and size must be 1D tensors")
        if start[0] != len(data) or size[0] != len(data):
            raise ValueError(
                f"{ERR_PREFIX}: start and size lengths must equal data rank"
            )
        if len(out) != len(data):
            raise ValueError(f"{ERR_PREFIX}: output rank must equal data rank")
        if math.prod(out) > math.prod(data):
            raise ValueError(f"{ERR_PREFIX}: output size must be <= data input size")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: data input and output dtypes must match")
        if input_dtypes[1] not in (DType.INT32, DType.INT64) or input_dtypes[2] not in (
            DType.INT32,
            DType.INT64,
        ):
            raise ValueError(
                f"{ERR_PREFIX}: start and size dtypes must be INT32 or INT64"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "INPUT_ELEMENTS": int(input_dict["total_elements"]),
                "OUTPUT_ELEMENTS": int(input_dict["output_elements"]),
                "RANK": int(input_dict["rank"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        return {
            "INPUT_ELEMENTS": math.prod(input_shapes[0]),
            "OUTPUT_ELEMENTS": math.prod(self.op_input.output_shapes[0]),
            "RANK": len(input_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[1],
        }
