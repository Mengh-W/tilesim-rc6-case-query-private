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


def zeros_like(
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Fill the complete output tensor with zeros."""
    zero = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)
    tmp = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.broadcast(tmp, zero)
    T.TensorOp.store(tmp)


@op_registry.register(OpType.ZerosLike, BackendType.THEO)
class TheoZerosLike(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return zeros_like

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"output_elements", "output_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.zeros_like]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_shapes = self.op_input.output_shapes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) > 1:
            raise ValueError("[TheoOp.zeros_like]: inputs len must be <= 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.zeros_like]: outputs len must be 1")
        if not output_shapes[0] or math.prod(output_shapes[0]) <= 0:
            raise ValueError("[TheoOp.zeros_like]: output must not be empty")
        if len(output_dtypes) != 1:
            raise ValueError("[TheoOp.zeros_like]: output dtypes len must be 1")
        if input_shapes and output_shapes[0] != input_shapes[0]:
            raise ValueError("[TheoOp.zeros_like]: output shape must match input")
        if input_dtypes and output_dtypes[0] != input_dtypes[0]:
            raise ValueError("[TheoOp.zeros_like]: output dtype must match input")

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
