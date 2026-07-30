# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, dtype = T.define_symbol(2)


def dsa_random_uniform(
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Generate uniformly distributed values and overwrite the output tensor."""
    output_ub = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.random_uniform(output_ub)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.DSARandomUniform, BackendType.THEO)
class TheoDSARandomUniform(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return dsa_random_uniform

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["output_elements", "output_dtype"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.dsa_random_uniform]: missing required input_dict key '{key}'"
                    )
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes

        if input_shapes:
            raise ValueError("[TheoOp.dsa_random_uniform]: inputs len must be 0")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.dsa_random_uniform]: outputs len must be 1")
        if not output_shapes[0] or math.prod(output_shapes[0]) <= 0:
            raise ValueError("[TheoOp.dsa_random_uniform]: output must not be empty")
        if len(output_dtypes) != 1:
            raise ValueError("[TheoOp.dsa_random_uniform]: output dtypes len must be 1")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": input_dict["output_elements"],
                "dtype": input_dict["output_dtype"],
            }

        return {
            "m": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.output_dtypes[0],
        }
