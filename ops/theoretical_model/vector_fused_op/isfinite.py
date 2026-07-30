# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical model for IsFinite."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

ELEMENTS, input_dtype = T.define_symbol(2)
ERR_PREFIX = "[TheoOp.IsFinite]"


def isfinite(
    src: Tensor(shape=[ELEMENTS], dtype=input_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ELEMENTS], dtype=DType.BOOL, mem_loc=MemLoc.GM),
):
    """Evaluate ``abs(src) < +inf`` elementwise.

    This is false for both infinities and NaNs, matching IsFinite semantics.
    The positive-infinity scalar is an internal kernel attribute.
    """
    abs_ub = Tensor(shape=[ELEMENTS], dtype=input_dtype, mem_loc=MemLoc.UB)
    infinity = Tensor(shape=[1], dtype=input_dtype, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[ELEMENTS], dtype=DType.BOOL, mem_loc=MemLoc.UB)

    T.TensorOp.abs(abs_ub, src)
    T.TensorOp.less(out_ub, abs_ub, infinity)
    T.TensorOp.store(out_ub)


@op_registry.register(OpType.IsFinite, BackendType.THEO)
class TheoIsFinite(TheoreticalOperator):
    operator_dsl = isfinite

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"total_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 1")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 1 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")
        if not input_shapes[0] or math.prod(input_shapes[0]) <= 0:
            raise ValueError(f"{ERR_PREFIX}: input must be non-empty")
        if output_shapes[0] != input_shapes[0]:
            raise ValueError(f"{ERR_PREFIX}: output shape must match input")
        if output_dtypes[0] != DType.BOOL:
            raise ValueError(f"{ERR_PREFIX}: output dtype must be BOOL")
        if input_dtypes[0] not in (DType.FP16, DType.BF16, DType.FP32):
            raise ValueError(f"{ERR_PREFIX}: input dtype must be FP16, BF16, or FP32")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ELEMENTS": int(input_dict["total_elements"]),
                "input_dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "ELEMENTS": math.prod(self.op_input.input_shapes[0]),
            "input_dtype": self.op_input.input_dtypes[0],
        }
