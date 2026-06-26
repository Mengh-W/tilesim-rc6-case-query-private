# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

SIZE, dtype = T.define_symbol(2)


def memset(
    output: Tensor(shape=[SIZE], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Fill the complete output tensor with a constant value."""
    value = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[SIZE], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.broadcast(output_ub, value)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.MemSet, BackendType.THEO)
class TheoMemSet(TheoreticalOperator):
    operator_dsl = memset

    def _input_check(self):
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.memset]: outputs len must be 1")
        if not output_shapes[0] or math.prod(output_shapes[0]) <= 0:
            raise ValueError("[TheoOp.memset]: output must not be empty")
        if len(output_dtypes) != 1:
            raise ValueError("[TheoOp.memset]: output dtypes len must be 1")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {
            "SIZE": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.output_dtypes[0],
        }
