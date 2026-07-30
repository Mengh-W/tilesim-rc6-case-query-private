# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

total_size, index_size, update_size, data_dtype, index_dtype = T.define_symbol(5)


def index_put_v2(
    src: Tensor(shape=[total_size], dtype=data_dtype, mem_loc=MemLoc.GM),
    indices: Tensor(shape=[index_size], dtype=index_dtype, mem_loc=MemLoc.GM),
    values: Tensor(shape=[update_size], dtype=data_dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[total_size], dtype=data_dtype, mem_loc=MemLoc.GM),
):
    """Update indexed positions and write the complete result tensor."""
    output_ub = Tensor(shape=[total_size], dtype=data_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.index_put(output_ub, src, indices, values)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.IndexPutV2, BackendType.THEO)
class TheoIndexPutV2(TheoreticalOperator):
    operator_dsl = index_put_v2

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = [
                "total_size",
                "index_size",
                "update_size",
                "input_dtype",
                "index_dtype",
            ]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.index_put_v2]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) < 3:
            raise ValueError("[TheoOp.index_put_v2]: inputs len must be >= 3")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.index_put_v2]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                "[TheoOp.index_put_v2]: source and output shapes must match"
            )
        if len(input_dtypes) != len(input_shapes) or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.index_put_v2]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError(
                "[TheoOp.index_put_v2]: source and output dtypes must match"
            )
        if input_dtypes[1] != input_dtypes[0]:
            raise ValueError(
                "[TheoOp.index_put_v2]: values dtype must match source dtype"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "total_size": int(input_dict["total_size"]),
                "index_size": int(input_dict["index_size"]),
                "update_size": int(input_dict["update_size"]),
                "data_dtype": DType.from_str(input_dict["input_dtype"]),
                "index_dtype": DType.from_str(input_dict["index_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        return {
            "total_size": math.prod(input_shapes[0]),
            "index_size": sum(math.prod(shape) for shape in input_shapes[1:-1]),
            "update_size": math.prod(input_shapes[-1]),
            "data_dtype": input_dtypes[0],
            "index_dtype": input_dtypes[1],
        }
