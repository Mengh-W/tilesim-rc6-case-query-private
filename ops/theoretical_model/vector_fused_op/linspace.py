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


def linspace(
    start: Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.GM),
    end: Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Generate evenly spaced values from start to end."""
    output_ub = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.range(output_ub, start, end)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.LinSpace, BackendType.THEO)
class TheoLinSpace(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return linspace

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"output_elements", "output_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.linspace]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) > 3:
            raise ValueError("[TheoOp.linspace]: inputs len must be <= 3")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.linspace]: outputs len must be 1")
        if not output_shapes[0] or math.prod(output_shapes[0]) <= 0:
            raise ValueError("[TheoOp.linspace]: output must not be empty")

        if math.prod(input_shapes[0]) != 1:
            raise ValueError("[TheoOp.linspace]: start must be scalar")

        if math.prod(input_shapes[1]) != 1:
            raise ValueError("[TheoOp.linspace]: end must be scalar")
        if len(input_dtypes) != 2 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.linspace]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0] or input_dtypes[1] != output_dtypes[0]:
            raise ValueError("[TheoOp.linspace]: input and output dtypes must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["output_dtype"]),
            }

        return {
            "m": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.output_dtypes[0],
        }
