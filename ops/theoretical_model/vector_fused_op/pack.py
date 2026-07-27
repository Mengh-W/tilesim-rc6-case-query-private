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


def pack(
    packed_inputs: Tensor(shape=[elements], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[elements], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Pack logical input tensors into one output with a newly inserted axis."""
    output_ub = Tensor(shape=[elements], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.pack(output_ub, packed_inputs)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.Pack, BackendType.THEO)
class TheoPack(TheoreticalOperator):
    operator_dsl = pack

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"total_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.pack]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if not input_shapes:
            raise ValueError("[TheoOp.pack]: inputs len must be >= 1")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.pack]: outputs len must be 1")
        if any(shape != input_shapes[0] for shape in input_shapes[1:]):
            raise ValueError("[TheoOp.pack]: all input shapes must match")
        if len(input_dtypes) != len(input_shapes) or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.pack]: dtype count mismatch")
        if any(input_dtype != input_dtypes[0] for input_dtype in input_dtypes[1:]):
            raise ValueError("[TheoOp.pack]: all input dtypes must match")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError("[TheoOp.pack]: output dtype must match inputs")

        input_elements = sum(math.prod(shape) for shape in input_shapes)
        if math.prod(output_shapes[0]) != input_elements:
            raise ValueError("[TheoOp.pack]: output size must equal total input size")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "elements": int(input_dict["total_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "elements": sum(math.prod(shape) for shape in self.op_input.input_shapes),
            "dtype": self.op_input.input_dtypes[0],
        }
