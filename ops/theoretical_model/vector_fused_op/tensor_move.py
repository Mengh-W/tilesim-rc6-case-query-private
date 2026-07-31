# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, dtype = T.define_symbol(2)


def tensor_move(
    src: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Move src to dst without vector arithmetic."""
    output_ub = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.tensor_move(output_ub, src)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.TensorMove, BackendType.THEO)
class TheoTensorMove(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return tensor_move

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"total_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.tensor_move]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.tensor_move]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.tensor_move]: outputs len must be 1")
        if not input_shapes[0] or not output_shapes[0]:
            raise ValueError("[TheoOp.tensor_move]: input and output must not be empty")
        if math.prod(output_shapes[0]) != math.prod(input_shapes[0]):
            raise ValueError("[TheoOp.tensor_move]: output size must match input size")
        if len(input_dtypes) != 1 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.tensor_move]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError("[TheoOp.tensor_move]: input and output dtypes must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["total_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "m": math.prod(self.op_input.input_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
        }
