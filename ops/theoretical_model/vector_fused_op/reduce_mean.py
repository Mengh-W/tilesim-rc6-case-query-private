# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from ops.theoretical_model.vector_fused_op.reduce_max import ReduceExtraParam

OUTER, REDUCE, dtype = T.define_symbol(3)


def reduce_mean(
    src: Tensor(shape=[OUTER, REDUCE], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[OUTER, 1], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Reduce src to its mean over the flattened reduction axes."""
    reduce_out = Tensor(shape=[OUTER, 1], dtype=dtype, mem_loc=MemLoc.UB)
    div_factor = Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.reduce_sum(reduce_out, src, config={"reduce_axis": 1})
    T.TensorOp.divs(reduce_out, reduce_out, div_factor)
    T.TensorOp.store(reduce_out)


@op_registry.register(OpType.ReduceMean, BackendType.THEO)
class TheoReduceMean(TheoreticalOperator):
    extra_param_class = ReduceExtraParam

    @property
    def operator_dsl(self):
        return reduce_mean

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"reduce_elements", "non_reduce_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.reduce_mean]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.reduce_mean]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.reduce_mean]: outputs len must be 1")
        if not input_shapes[0] or not output_shapes[0]:
            raise ValueError("[TheoOp.reduce_mean]: input and output must not be empty")
        if len(input_dtypes) != 1 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.reduce_mean]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError("[TheoOp.reduce_mean]: input and output dtypes must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "OUTER": int(input_dict["non_reduce_elements"]),
                "REDUCE": int(input_dict["reduce_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        input_shape = self.op_input.input_shapes[0]
        param: ReduceExtraParam = self.op_input.param
        reduce_axes = param.reduce_axis if param.reduce_axis else [-1]
        if any(
            axis < -len(input_shape) or axis >= len(input_shape) for axis in reduce_axes
        ):
            raise ValueError("[TheoOp.reduce_mean]: reduce axis out of range")
        normalized_axes = {axis % len(input_shape) for axis in reduce_axes}
        if len(normalized_axes) != len(reduce_axes):
            raise ValueError("[TheoOp.reduce_mean]: reduce axes must be unique")

        reduce_size = math.prod(input_shape[axis] for axis in normalized_axes)
        outer_size = math.prod(input_shape) // reduce_size
        if math.prod(self.op_input.output_shapes[0]) != outer_size:
            raise ValueError(
                "[TheoOp.reduce_mean]: output size does not match reduction axes"
            )

        return {
            "OUTER": outer_size,
            "REDUCE": reduce_size,
            "dtype": self.op_input.input_dtypes[0],
        }
