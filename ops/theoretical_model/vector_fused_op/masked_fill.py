# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

src_size, mask_size, src_dtype, mask_dtype = T.define_symbol(4)


def masked_fill(
    src: Tensor(shape=[src_size], dtype=src_dtype, mem_loc=MemLoc.GM),
    mask: Tensor(shape=[mask_size], dtype=mask_dtype, mem_loc=MemLoc.GM),
    dst: Tensor(shape=[src_size], dtype=src_dtype, mem_loc=MemLoc.GM),
):
    """Model in-place masked scalar fill: dst = where(mask, value, src)."""
    value = Tensor(shape=[1], dtype=src_dtype, mem_loc=MemLoc.UB)
    mask_broadcast = Tensor(shape=[src_size], dtype=mask_dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[src_size], dtype=src_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.broadcast(mask_broadcast, mask)
    T.TensorOp.select(output_ub, src, mask_broadcast, value)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.MaskedFill, BackendType.THEO)
class TheoMaskedFill(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return masked_fill

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"src_size", "mask_size", "src_dtype", "mask_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.masked_fill]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) > 3:
            raise ValueError("[TheoOp.masked_fill]: inputs len must be <= 3")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.masked_fill]: outputs len must be 1")

        if output_shapes[0] != input_shapes[0]:
            raise ValueError("[TheoOp.masked_fill]: output shape must match input")
        if len(input_shapes[1]) > len(input_shapes[0]):
            raise ValueError("[TheoOp.masked_fill]: mask rank must not exceed src rank")
        for src_dim, mask_dim in zip(
            reversed(input_shapes[0]), reversed(input_shapes[1])
        ):
            if mask_dim != 1 and mask_dim != src_dim:
                raise ValueError(
                    "[TheoOp.masked_fill]: mask shape is not broadcastable"
                )
        if len(input_dtypes) != 3 or len(output_dtypes) != 1:
            raise ValueError("[TheoOp.masked_fill]: dtype count mismatch")
        if input_dtypes[1] != DType.BOOL:
            raise ValueError("[TheoOp.masked_fill]: mask dtype must be BOOL")
        if input_dtypes[0] != output_dtypes[0]:
            raise ValueError(
                "[TheoOp.masked_fill]: src and output dtypes must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "src_size": int(input_dict["src_size"]),
                "mask_size": int(input_dict["mask_size"]),
                "src_dtype": DType.from_str(input_dict["src_dtype"]),
                "mask_dtype": DType.from_str(input_dict["mask_dtype"]),
            }

        return {
            "src_size": math.prod(self.op_input.input_shapes[0]),
            "mask_size": math.prod(self.op_input.input_shapes[1]),
            "src_dtype": self.op_input.input_dtypes[0],
            "mask_dtype": self.op_input.input_dtypes[1],
        }
