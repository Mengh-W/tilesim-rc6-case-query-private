# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, dtype = T.define_symbol(2)


def not_equal_op(
    src: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[m], dtype=DType.BOOL, mem_loc=MemLoc.GM),
):
    """Compare src against an internal scalar attribute."""
    scalar = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[m], dtype=DType.BOOL, mem_loc=MemLoc.UB)

    T.TensorOp.not_equal(output_ub, src, scalar)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.NotEqual, BackendType.THEO)
class TheoNotEqual(TheoreticalOperator):
    operator_dsl = not_equal_op

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"total_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.not_equal]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) > 2:
            raise ValueError("[TheoOp.not_equal]: inputs len must be <= 2")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.not_equal]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError("[TheoOp.not_equal]: output shape must match input")
        if output_dtypes[0] != DType.BOOL:
            raise ValueError("[TheoOp.not_equal]: output dtype must be BOOL")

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
