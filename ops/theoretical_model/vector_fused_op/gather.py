# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for Gather / embedding lookup."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

ROWS, COLS, INDEX_COUNT, data_dtype, index_dtype = T.define_symbol(5)
ERR_PREFIX = "[TheoOp.Gather]"


def gather(
    data: Tensor(shape=[ROWS, COLS], dtype=data_dtype, mem_loc=MemLoc.GM),
    indices: Tensor(shape=[INDEX_COUNT], dtype=index_dtype, mem_loc=MemLoc.GM),
    attribute: Tensor(shape=[1], dtype=index_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[INDEX_COUNT, COLS], dtype=data_dtype, mem_loc=MemLoc.GM),
):
    """Gather indexed rows without materializing the full source tensor."""
    indices_ub = Tensor(shape=[INDEX_COUNT], dtype=index_dtype, mem_loc=MemLoc.UB)
    attribute_ub = Tensor(shape=[1], dtype=index_dtype, mem_loc=MemLoc.UB)
    selected_rows = Tensor(
        shape=[INDEX_COUNT, COLS], dtype=data_dtype, mem_loc=MemLoc.GM
    )
    out_ub = Tensor(shape=[INDEX_COUNT, COLS], dtype=data_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(indices_ub, indices)
    T.TensorOp.null_op(attribute_ub, attribute)
    # The gather engine reads only indexed rows, not the full embedding table.
    T.TensorOp.null_op(out_ub, selected_rows)
    T.TensorOp.store(out_ub)


@op_registry.register(OpType.Gather, BackendType.THEO)
class TheoGather(TheoreticalOperator):
    operator_dsl = gather

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "rows",
                "cols",
                "index_count",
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

        if len(input_shapes) != 3 or len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: requires 3 inputs and 1 output")
        if len(input_dtypes) != 3 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")
        if len(input_shapes[0]) != 2 or not input_shapes[1]:
            raise ValueError(
                f"{ERR_PREFIX}: data must be 2D and indices must be non-empty"
            )
        if math.prod(input_shapes[2]) != 1:
            raise ValueError(f"{ERR_PREFIX}: third input must be a scalar attribute")
        if output_shapes[0] != [0]:
            expected = [math.prod(input_shapes[1]), input_shapes[0][1]]
            if output_shapes[0] != expected:
                raise ValueError(
                    f"{ERR_PREFIX}: output shape must be {expected} or dynamic [0]"
                )
        if input_dtypes[1] not in (DType.INT32, DType.INT64):
            raise ValueError(f"{ERR_PREFIX}: indices dtype must be INT32 or INT64")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must match data dtype")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROWS": int(input_dict["rows"]),
                "COLS": int(input_dict["cols"]),
                "INDEX_COUNT": int(input_dict["index_count"]),
                "data_dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        data, indices, _ = self.op_input.input_shapes
        return {
            "ROWS": data[0],
            "COLS": data[1],
            "INDEX_COUNT": math.prod(indices),
            "data_dtype": self.op_input.input_dtypes[0],
            "index_dtype": self.op_input.input_dtypes[1],
        }
