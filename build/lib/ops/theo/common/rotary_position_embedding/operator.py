# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from typing import Any
from core.common.backend_config import ResolvedBackend, FitParamKey
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, MemLoc

from .dsl import rotary_position_embedding

@op_registry.register(OpType.RotaryPositionEmbedding, BackendType.THEO)
class TheoRotaryPositionEmbedding(TheoreticalOperator):
    operator_dsl = rotary_position_embedding

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoRotaryPositionEmbedding.op_name}]: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoRotaryPositionEmbedding.op_name}]: outputs len must be 1")
        if input_shapes[1] != input_shapes[2]:
            raise ValueError(f"[TheoOp.{TheoRotaryPositionEmbedding.op_name}]: sin shape and cos shape must be equal")
        if input_shapes[0][-1] != output_shapes[0][-1] or input_shapes[1][-1] != output_shapes[0][-1] \
                or input_shapes[2][-1] != output_shapes[0][-1]:
            raise ValueError(
                f"[TheoOp.{TheoRotaryPositionEmbedding.op_name}]: input_shape and output_shape last dim must be equal")
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        """
            InputShapes:
            1.x
            2.cos
            3.sin

            OutputShapes:
            1.output
        """
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        dynamic_shape = {
            'x_size': math.prod(output_shapes[0]),
            'sin_cos_size': math.prod(input_shapes[1]),
            'dtype': input_dtypes[0]
        }
        return dynamic_shape

    def _adjust_coeff(self, backend_config: ResolvedBackend):
        fit_param = backend_config.eval_config.fit_param

        if FitParamKey.BW_COEFF not in fit_param:
            fit_param[FitParamKey.BW_COEFF] = 0.04

        if FitParamKey.COMP_COEFF not in fit_param:
            fit_param[FitParamKey.COMP_COEFF] = 1.0

        if FitParamKey.SCALAR_TIME not in fit_param:
            fit_param[FitParamKey.SCALAR_TIME] = 2.7
