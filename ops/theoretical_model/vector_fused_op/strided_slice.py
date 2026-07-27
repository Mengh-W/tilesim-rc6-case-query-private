# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

elements, dtype = T.define_symbol(2)


def strided_slice(
    selected_input: Tensor(shape=[elements], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[elements], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Materialize selected strided elements into a dense output."""
    output_ub = Tensor(shape=[elements], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.strided_slice(output_ub, selected_input)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.StridedSlice, BackendType.THEO)
class TheoStridedSlice(TheoreticalOperator):
    operator_dsl = strided_slice

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"output_elements", "output_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.strided_slice]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if not input_shapes:
            raise ValueError("[TheoOp.strided_slice]: inputs len must be >= 1")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.strided_slice]: outputs len must be 1")
        if not input_shapes[0] or not output_shapes[0]:
            raise ValueError(
                "[TheoOp.strided_slice]: data input and output must not be empty"
            )
        if math.prod(output_shapes[0]) > math.prod(input_shapes[0]):
            raise ValueError(
                "[TheoOp.strided_slice]: output size must be <= data input size"
            )
        if len(input_dtypes) != len(input_shapes) or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.strided_slice]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError(
                "[TheoOp.strided_slice]: data input and output dtypes must match"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "elements": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["output_dtype"]),
            }

        return {
            "elements": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.output_dtypes[0],
        }
