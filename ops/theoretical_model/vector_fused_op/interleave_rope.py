# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

x_size, sin_cos_size, dtype = T.define_symbol(3)


def interleave_rope(
    x: Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.GM),
    cos: Tensor(shape=[sin_cos_size], dtype=dtype, mem_loc=MemLoc.GM),
    sin: Tensor(shape=[sin_cos_size], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Apply RoPE using adjacent even/odd feature pairs."""
    x_ub = Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.UB)
    rotated_ub = Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.UB)
    sin_cos_ub = Tensor(shape=[sin_cos_size], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[x_size], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(x_ub, x)
    T.TensorOp.copy(rotated_ub, x_ub)
    T.TensorOp.null_op(sin_cos_ub, cos)
    T.TensorOp.mul(output_ub, x_ub, sin_cos_ub)
    T.TensorOp.null_op(sin_cos_ub, sin)
    T.TensorOp.mul(rotated_ub, rotated_ub, sin_cos_ub)
    T.TensorOp.add(output_ub, output_ub, rotated_ub)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.InterleaveRope, BackendType.THEO)
class TheoInterleaveRope(TheoreticalOperator):
    operator_dsl = interleave_rope

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["x_size", "sin_cos_size", "input_dtype"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.interleave_rope]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 3:
            raise ValueError("[TheoOp.interleave_rope]: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.interleave_rope]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                "[TheoOp.interleave_rope]: input and output shapes must match"
            )
        if input_shapes[1] != input_shapes[2]:
            raise ValueError("[TheoOp.interleave_rope]: cos and sin shapes must match")
        if input_shapes[0][-1] != input_shapes[1][-1]:
            raise ValueError("[TheoOp.interleave_rope]: rotary dimensions must match")
        if input_shapes[0][-1] % 2 != 0:
            raise ValueError("[TheoOp.interleave_rope]: rotary dimension must be even")
        if len(input_dtypes) != 3 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.interleave_rope]: dtype count mismatch")
        if any(dtype != input_dtypes[0] for dtype in input_dtypes[1:]):
            raise ValueError("[TheoOp.interleave_rope]: all input dtypes must match")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError("[TheoOp.interleave_rope]: output dtype must match inputs")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "x_size": int(input_dict["x_size"]),
                "sin_cos_size": int(input_dict["sin_cos_size"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "x_size": math.prod(self.op_input.output_shapes[0]),
            "sin_cos_size": math.prod(self.op_input.input_shapes[1]),
            "dtype": self.op_input.input_dtypes[0],
        }
