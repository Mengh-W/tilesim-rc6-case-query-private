# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for MaskedSelectV3."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

SOURCE_ELEMENTS, MASK_ELEMENTS, BROADCAST_ELEMENTS, OUTPUT_ELEMENTS, data_dtype = (
    T.define_symbol(5)
)
ERR_PREFIX = "[TheoOp.MaskedSelectV3]"


def masked_select_v3(
    src: Tensor(shape=[SOURCE_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.GM),
    mask: Tensor(shape=[MASK_ELEMENTS], dtype=DType.BOOL, mem_loc=MemLoc.GM),
    out: Tensor(shape=[OUTPUT_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.GM),
):
    """Scan the broadcast input/mask pair and compact selected values."""
    src_view = Tensor(shape=[BROADCAST_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.GM)
    mask_view = Tensor(shape=[BROADCAST_ELEMENTS], dtype=DType.BOOL, mem_loc=MemLoc.GM)
    src_ub = Tensor(shape=[BROADCAST_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.UB)
    mask_ub = Tensor(shape=[BROADCAST_ELEMENTS], dtype=DType.BOOL, mem_loc=MemLoc.UB)
    zero = Tensor(shape=[1], dtype=data_dtype, mem_loc=MemLoc.UB)
    selected = Tensor(shape=[BROADCAST_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[OUTPUT_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.as_strided(src_view, src)
    T.TensorOp.as_strided(mask_view, mask)
    T.TensorOp.null_op(src_ub, src_view)
    T.TensorOp.null_op(mask_ub, mask_view)
    T.TensorOp.select(selected, src_ub, mask_ub, zero)
    T.TensorOp.as_strided(out_ub, selected)
    T.TensorOp.store(out_ub)


def _broadcast_shape(lhs: list[int], rhs: list[int]) -> list[int]:
    result = []
    for lhs_dim, rhs_dim in zip(reversed(lhs), reversed(rhs)):
        if lhs_dim != rhs_dim and lhs_dim != 1 and rhs_dim != 1:
            raise ValueError(
                f"{ERR_PREFIX}: input and mask shapes are not broadcastable"
            )
        result.append(max(lhs_dim, rhs_dim))

    longer = lhs if len(lhs) > len(rhs) else rhs
    result.extend(reversed(longer[: abs(len(lhs) - len(rhs))]))
    return list(reversed(result))


@op_registry.register(OpType.MaskedSelectV3, BackendType.THEO)
class TheoMaskedSelectV3(TheoreticalOperator):
    operator_dsl = masked_select_v3

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "total_elements",
                "mask_elements",
                "broadcast_elements",
                "output_elements",
                "input_dtype",
            }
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

        if len(input_shapes) != 2:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 2 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        src, mask = input_shapes
        out = output_shapes[0]
        if not src or not mask or not out:
            raise ValueError(f"{ERR_PREFIX}: input, mask, and output must be non-empty")
        broadcast_elements = math.prod(_broadcast_shape(src, mask))
        if len(out) != 1 or out[0] > broadcast_elements:
            raise ValueError(
                f"{ERR_PREFIX}: output must be 1D with at most {broadcast_elements} elements"
            )
        if input_dtypes[1] != DType.BOOL:
            raise ValueError(f"{ERR_PREFIX}: mask dtype must be BOOL")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must match input dtype")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "SOURCE_ELEMENTS": int(input_dict["total_elements"]),
                "MASK_ELEMENTS": int(input_dict["mask_elements"]),
                "BROADCAST_ELEMENTS": int(input_dict["broadcast_elements"]),
                "OUTPUT_ELEMENTS": int(input_dict["output_elements"]),
                "data_dtype": DType.from_str(input_dict["input_dtype"]),
            }

        src, mask = self.op_input.input_shapes
        return {
            "SOURCE_ELEMENTS": math.prod(src),
            "MASK_ELEMENTS": math.prod(mask),
            "BROADCAST_ELEMENTS": math.prod(_broadcast_shape(src, mask)),
            "OUTPUT_ELEMENTS": self.op_input.output_shapes[0][0],
            "data_dtype": self.op_input.input_dtypes[0],
        }
