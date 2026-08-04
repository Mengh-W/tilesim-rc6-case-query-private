# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
"""Theoretical lower bound for PadV3 / constant_pad_nd."""

import math
from typing import Any

from core.common import BackendType, DType, MemLoc, OpType, op_registry
from core.common.backend_config import BackendConfig, FitParamKey
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

INPUT_ELEMENTS, OUTPUT_ELEMENTS, PAD_ELEMENTS, data_dtype, pad_dtype = T.define_symbol(
    5
)
ERR_PREFIX = "[TheoOp.PadV3]"


def pad_v3(
    src: Tensor(shape=[INPUT_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.GM),
    paddings: Tensor(shape=[PAD_ELEMENTS], dtype=pad_dtype, mem_loc=MemLoc.GM),
    value: Tensor(shape=[1], dtype=data_dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[OUTPUT_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.GM),
):
    """Fill output with the pad value, then place the source into that buffer."""
    paddings_ub = Tensor(shape=[PAD_ELEMENTS], dtype=pad_dtype, mem_loc=MemLoc.UB)
    src_ub = Tensor(shape=[INPUT_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.UB)
    out_ub = Tensor(shape=[OUTPUT_ELEMENTS], dtype=data_dtype, mem_loc=MemLoc.UB)

    T.TensorOp.null_op(paddings_ub, paddings)
    T.TensorOp.broadcast(out_ub, value)
    T.TensorOp.null_op(src_ub, src)
    T.TensorOp.as_strided(out_ub, src_ub)
    T.TensorOp.store(out_ub)


@op_registry.register(OpType.PadV3, BackendType.THEO)
class TheoPadV3(TheoreticalOperator):
    operator_dsl = pad_v3

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "total_elements",
                "mask_elements",
                "broadcast_elements",
                "output_elements",
                "input_dtype",
                "pad_dtype",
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

        if len(input_shapes) != 3:
            raise ValueError(f"{ERR_PREFIX}: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: outputs len must be 1")
        if len(input_dtypes) != 3 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")

        src, paddings, value = input_shapes
        out = output_shapes[0]
        if not src or not out or len(src) != len(out):
            raise ValueError(
                f"{ERR_PREFIX}: source and output ranks must match and be non-empty"
            )
        if len(paddings) != 1 or paddings[0] != 2 * len(src):
            raise ValueError(f"{ERR_PREFIX}: paddings shape must be [{2 * len(src)}]")
        if math.prod(value) != 1:
            raise ValueError(f"{ERR_PREFIX}: pad value must be a scalar")
        if any(dim <= 0 for dim in src + out):
            raise ValueError(
                f"{ERR_PREFIX}: source and output dimensions must be positive"
            )
        if input_dtypes[1] not in (DType.INT32, DType.INT64):
            raise ValueError(f"{ERR_PREFIX}: paddings dtype must be INT32 or INT64")
        if input_dtypes[0] != input_dtypes[2] or output_dtypes[0] != input_dtypes[0]:
            raise ValueError(
                f"{ERR_PREFIX}: source, pad value, and output dtypes must match"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "INPUT_ELEMENTS": int(input_dict["total_elements"]),
                "OUTPUT_ELEMENTS": int(input_dict["output_elements"]),
                "PAD_ELEMENTS": int(input_dict["mask_elements"]),
                "data_dtype": DType.from_str(input_dict["input_dtype"]),
                "pad_dtype": DType.from_str(input_dict["pad_dtype"]),
            }

        return {
            "INPUT_ELEMENTS": math.prod(self.op_input.input_shapes[0]),
            "OUTPUT_ELEMENTS": math.prod(self.op_input.output_shapes[0]),
            "PAD_ELEMENTS": self.op_input.input_shapes[1][0],
            "data_dtype": self.op_input.input_dtypes[0],
            "pad_dtype": self.op_input.input_dtypes[1],
        }

    def _adjust_coeff(self, backend_config: BackendConfig):
        fit_param = backend_config.eval_config.fit_param
        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 1.0
        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 1.0
        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 46.895
