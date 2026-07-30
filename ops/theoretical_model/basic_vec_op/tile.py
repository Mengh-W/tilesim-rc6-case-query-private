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


def tile(
    src: Tensor(shape=[m], dtype=dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[n], dtype=dtype, mem_loc=MemLoc.UB),
):
    """Tile/repeat src to dst shape."""
    T.TensorOp.tile(dst, src)
    T.TensorOp.store(dst)


@op_registry.register(OpType.Tile, BackendType.THEO)
class TheoTile(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return tile

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"total_elements", "output_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.tile]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) not in [1, 2]:
            raise ValueError("[TheoOp.tile]: inputs len must be 1 or 2")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.tile]: outputs len must be 1")
        if not input_shapes[0] or not output_shapes[0]:
            raise ValueError("[TheoOp.tile]: input and output must not be empty")
        if math.prod(output_shapes[0]) < math.prod(input_shapes[0]):
            raise ValueError("[TheoOp.tile]: output size must be >= input size")
        if math.prod(output_shapes[0]) % math.prod(input_shapes[0]) != 0:
            raise ValueError(
                "[TheoOp.tile]: output size must be a multiple of input size"
            )
        if len(input_dtypes) != len(input_shapes) or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.tile]: dtype count mismatch")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError("[TheoOp.tile]: data input and output dtypes must match")
        if len(input_shapes) == 2 and math.prod(input_shapes[1]) != len(
            output_shapes[0]
        ):
            raise ValueError(
                "[TheoOp.tile]: multiples metadata size must match output rank"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m": int(input_dict["total_elements"]),
                "n": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        return {
            "m": math.prod(input_shapes[0]),
            "n": math.prod(output_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
        }
