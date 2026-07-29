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


def as_strided(
    src: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Materialize a strided view into a dense output tensor."""
    output_ub = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.as_strided(output_ub, src)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.AsStrided, BackendType.THEO)
class TheoAsStrided(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return as_strided

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"output_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.as_strided]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) < 1:
            raise ValueError("[TheoOp.as_strided]: inputs len must be >= 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.as_strided]: outputs len must be 1")
        if not output_shapes[0] or math.prod(output_shapes[0]) <= 0:
            raise ValueError("[TheoOp.as_strided]: output must not be empty")
        if not input_dtypes or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.as_strided]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError("[TheoOp.as_strided]: input and output dtypes must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "m": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.output_dtypes[0],
        }
