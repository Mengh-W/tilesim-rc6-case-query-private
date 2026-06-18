# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, input_dtype, output_dtype = T.define_symbol(3)


def less(
    src: Tensor(shape=[m], dtype=input_dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[m], dtype=output_dtype, mem_loc=MemLoc.GM),
):
    """Model the tensor-scalar comparison y = src < scalar."""
    scalar = Tensor(shape=[1], dtype=input_dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[m], dtype=output_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.less(output_ub, src, scalar)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.Less, BackendType.THEO)
class TheoLess(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return less

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.less]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.less]: outputs len must be 1")

        if output_shapes[0] != input_shapes[0]:
            raise ValueError("[TheoOp.less]: output shape must match input")
        if len(self.op_input.input_dtypes) != 1 or len(self.op_input.output_dtypes) != 1:
            raise ValueError("[TheoOp.less]: dtype count mismatch")
        if self.op_input.output_dtypes[0] != DType.BOOL:
            raise ValueError("[TheoOp.less]: output dtype must be BOOL")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return {
            "m": math.prod(self.op_input.input_shapes[0]),
            "input_dtype": self.op_input.input_dtypes[0],
            "output_dtype": self.op_input.output_dtypes[0],
        }
