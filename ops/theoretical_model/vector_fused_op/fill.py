# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, dtype = T.define_symbol(2)


def fill(
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Fill the complete output tensor with a scalar attribute value."""
    value = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.broadcast(output_ub, value)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.Fill, BackendType.THEO)
class TheoFill(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return fill

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) > 1:
            raise ValueError("[TheoOp.fill]: inputs len must be <= 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.fill]: outputs len must be 1")
        if not output_shapes[0] or math.prod(output_shapes[0]) <= 0:
            raise ValueError("[TheoOp.fill]: output must not be empty")
        if len(output_dtypes) != 1:
            raise ValueError("[TheoOp.fill]: output dtypes len must be 1")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {
            "m": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.output_dtypes[0],
        }
