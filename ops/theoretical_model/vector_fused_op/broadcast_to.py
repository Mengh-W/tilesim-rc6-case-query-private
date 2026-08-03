# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m, n, dtype = T.define_symbol(3)


def broadcast_to(
    src: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[n], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Broadcast src to dst shape."""
    tmp = Tensor(shape=[n], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.broadcast(tmp, src)
    T.TensorOp.store(tmp)


@op_registry.register(OpType.BroadcastTo, BackendType.THEO)
class TheoBroadcastTo(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return broadcast_to

    def _input_check(self):
        input_dict = self.op_input.input_dict
        if input_dict:
            required_keys = {"total_elements", "output_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.broadcast_to]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) not in [1, 2]:
            raise ValueError("[TheoOp.broadcast_to]: inputs len must be 1 or 2")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.broadcast_to]: outputs len must be 1")
        if not input_shapes[0] or not output_shapes[0]:
            raise ValueError(
                "[TheoOp.broadcast_to]: input and output must not be empty"
            )
        if math.prod(output_shapes[0]) < math.prod(input_shapes[0]):
            raise ValueError("[TheoOp.broadcast_to]: output size must be >= input size")
        if len(input_shapes[0]) > len(output_shapes[0]):
            raise ValueError("[TheoOp.broadcast_to]: input rank must be <= output rank")
        aligned_input_shape = [1] * (
            len(output_shapes[0]) - len(input_shapes[0])
        ) + input_shapes[0]
        if any(
            src_dim not in [1, dst_dim]
            for src_dim, dst_dim in zip(aligned_input_shape, output_shapes[0])
        ):
            raise ValueError(
                "[TheoOp.broadcast_to]: input shape is not broadcastable to output"
            )
        if len(input_dtypes) != len(input_shapes) or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.broadcast_to]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError(
                "[TheoOp.broadcast_to]: data input and output dtypes must match"
            )
        if len(input_shapes) == 2 and math.prod(input_shapes[1]) != len(
            output_shapes[0]
        ):
            raise ValueError(
                "[TheoOp.broadcast_to]: shape metadata size must match output rank"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["total_elements"]),
                "n": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "m": math.prod(self.op_input.input_shapes[0]),
            "n": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
        }
