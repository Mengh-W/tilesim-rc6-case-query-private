# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

rows, cols, dtype = T.define_symbol(3)


def sort(
    src: Tensor(shape=[rows, cols], dtype=dtype, mem_loc=MemLoc.GM),
    values_dst: Tensor(shape=[rows, cols], dtype=dtype, mem_loc=MemLoc.GM),
    indices_dst: Tensor(shape=[rows, cols], dtype=DType.INT32, mem_loc=MemLoc.GM),
):
    """Sort the last dimension and return values plus original indices."""
    values_ub = Tensor(shape=[rows, cols], dtype=dtype, mem_loc=MemLoc.UB)
    indices_ub = Tensor(shape=[rows, cols], dtype=DType.INT32, mem_loc=MemLoc.UB)

    T.TensorOp.bitsort(values_ub, src)
    T.TensorOp.sort_indices(indices_ub, src)
    T.TensorOp.store(values_ub)
    T.TensorOp.store(indices_ub)


@op_registry.register(OpType.Sort, BackendType.THEO)
class TheoSort(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return sort

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.sort]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) > 1:
            raise ValueError("[TheoOp.sort]: inputs len must be 1")
        if len(input_shapes[0]) != 2:
            raise ValueError("[TheoOp.sort]: input must be 2D")
        if len(output_shapes) != 2:
            raise ValueError("[TheoOp.sort]: outputs len must be 2")
        if output_shapes[0] != input_shapes[0] or output_shapes[1] != input_shapes[0]:
            raise ValueError("[TheoOp.sort]: output shapes must match input")
        if len(input_dtypes) != 1 or len(output_dtypes) != 2:
            raise ValueError("[TheoOp.sort]: dtype count mismatch")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError("[TheoOp.sort]: values dtype must match input")
        if output_dtypes[1] != DType.INT32:
            raise ValueError("[TheoOp.sort]: indices dtype must be INT32")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "rows": int(input_dict["row"]),
                "cols": int(input_dict["col"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "rows": self.op_input.input_shapes[0][0],
            "cols": self.op_input.input_shapes[0][1],
            "dtype": self.op_input.input_dtypes[0],
        }
