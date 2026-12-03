# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from typing import Any
from core.common.backend_config import ResolvedBackend, FitParamKey
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import dequant_swiglu_quant

@op_registry.register(OpType.DequantSwigluQuant, BackendType.THEO)
class TheoDequantSwigluQuant(TheoreticalOperator):
    operator_dsl = dequant_swiglu_quant

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 7:
            raise ValueError(f"[TheoOp.{TheoDequantSwigluQuant.op_name}]: inputs len must be 7")
        if len(output_shapes) != 2:
            raise ValueError(f"[TheoOp.{TheoDequantSwigluQuant.op_name}]: outputs len must be 2")
        if input_shapes[0][-1] != 2 * output_shapes[0][-1]:
            raise ValueError(
                f"[TheoOp.{TheoDequantSwigluQuant.op_name}]: input_shape last dim must be twice the size of output_shape last dim")
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        """
            InputShapes:
            1. x
            2. weightScaleOptional
            3. activationScaleOptional
            4. biasOptional
            5. quantScaleOptional
            6. quantOffsetOptional
            7. groupIndexOptional

            OutputShapes:
            1. yOut
            2. scaleOut
        """
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        dynamic_shape = {
            'x_shape': math.prod(input_shapes[0]),
            'yout_shape': math.prod(output_shapes[0]),
            'i_dtype': input_dtypes[0],
            'o_dtype': output_dtypes[0],
            'scale_dtype': output_dtypes[1],
        }
        return dynamic_shape

    def _adjust_coeff(self, backend_config: ResolvedBackend):
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 8.0

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 5.0

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 1.0
