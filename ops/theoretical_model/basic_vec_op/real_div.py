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


def real_div(
    src1: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    src2: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
):
    """y = src1 / src2."""
    tmp = Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.div(tmp, src1, src2)
    T.TensorOp.store(tmp)


@op_registry.register(OpType.RealDiv, BackendType.THEO)
class TheoRealDiv(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return real_div

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {"total_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.real_div]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 2:
            raise ValueError("[TheoOp.real_div]: inputs len must be 2")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.real_div]: outputs len must be 1")

        if input_shapes[0] != input_shapes[1]:
            raise ValueError("[TheoOp.real_div]: input shapes must match")

        if output_shapes[0] != input_shapes[0]:
            raise ValueError("[TheoOp.real_div]: output shape must match input")
        if len(input_dtypes) != 2 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.real_div]: dtype count mismatch")
        if input_dtypes[0] != input_dtypes[1] or input_dtypes[0] != output_dtypes[0]:
            raise ValueError("[TheoOp.real_div]: input and output dtypes must be equal")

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
