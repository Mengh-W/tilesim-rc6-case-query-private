# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, n, dtype, out_dtype = T.define_symbol(4)


def nonzero(
    src: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[n], dtype=out_dtype, mem_loc=MemLoc.GM),
):
    """Model input scan and dynamic nonzero-index output generation."""
    zero = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)
    mask = Tensor(shape=[m], dtype=DType.BOOL, mem_loc=MemLoc.UB)
    index_start = Tensor(shape=[1], dtype=out_dtype, mem_loc=MemLoc.UB)
    index_end = Tensor(shape=[1], dtype=out_dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[n], dtype=out_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.not_equal(mask, src, zero)
    T.TensorOp.range(output_ub, index_start, index_end)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.NonZero, BackendType.THEO)
class TheoNonZero(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return nonzero

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "total_elements",
                "output_elements",
                "input_dtype",
                "output_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.nonzero]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.nonzero]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.nonzero]: outputs len must be 1")
        if not input_shapes[0] or math.prod(input_shapes[0]) <= 0:
            raise ValueError("[TheoOp.nonzero]: input must not be empty")
        if not output_shapes[0] or any(dim < 0 for dim in output_shapes[0]):
            raise ValueError("[TheoOp.nonzero]: output shape is invalid")
        if len(input_dtypes) != 1 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.nonzero]: dtype count mismatch")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["total_elements"]),
                "n": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
                "out_dtype": DType.from_str(input_dict["output_dtype"]),
            }

        return {
            "m": math.prod(self.op_input.input_shapes[0]),
            "n": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
            "out_dtype": self.op_input.output_dtypes[0],
        }
