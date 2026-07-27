# Copyright (c) Huawei Technologies Co., Ltd. 2025-2026. All rights reserved.
"""Theoretical lower bound for FloorDiv tensor-scalar inputs."""

import math
from typing import Any

from core.common import BackendType, MemLoc, OpType, op_registry
from core.common.backend_config import BackendConfig, FitParamKey
from core.common.entity import DType
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

ELEMENTS, dtype = T.define_symbol(2)
ERR_PREFIX = "[TheoOp.FloorDiv]"


def floor_div(
    dividend: Tensor(shape=[ELEMENTS], dtype=dtype, mem_loc=MemLoc.GM),
    divisor: Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ELEMENTS], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Model the elementwise tensor-scalar division data path.

    AICPU provides the integer-rounding semantics. The existing scalar-time
    fit below remains the CPU launch baseline when fitting is enabled.
    """
    out_ub = Tensor(shape=[ELEMENTS], dtype=dtype, mem_loc=MemLoc.UB)
    T.TensorOp.div(out_ub, dividend, divisor)
    T.TensorOp.store(out_ub)


@op_registry.register(OpType.FloorDiv, BackendType.THEO)
class TheoFloorDiv(TheoreticalOperator):
    operator_dsl = floor_div

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "total_elements",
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
        if not input_shapes[0] or math.prod(input_shapes[0]) <= 0:
            raise ValueError(f"{ERR_PREFIX}: dividend must be non-empty")
        if math.prod(input_shapes[1]) != 1:
            raise ValueError(f"{ERR_PREFIX}: divisor must be a scalar")
        if output_shapes[0] != input_shapes[0]:
            raise ValueError(f"{ERR_PREFIX}: output shape must match dividend")
        if input_dtypes[0] != input_dtypes[1] or output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: input and output dtypes must match")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ELEMENTS": int(input_dict["total_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "ELEMENTS": math.prod(self.op_input.input_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
        }

    def _adjust_coeff(self, backend_config: BackendConfig):
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 1.0

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 1.0

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 45.51
