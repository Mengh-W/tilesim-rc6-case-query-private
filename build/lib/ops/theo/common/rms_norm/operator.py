# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import rms_norm

@op_registry.register(OpType.RmsNorm, BackendType.THEO)
class TheoRMSNorm(TheoreticalOperator):
    operator_dsl = rms_norm

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 2 and len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoRMSNorm.op_name}]: inputs len must be 2 or 3")
        if len(output_shapes) != 2:
            raise ValueError(f"[TheoOp.{TheoRMSNorm.op_name}]: outputs len must be 2")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(f"[TheoOp.{TheoRMSNorm.op_name}]: input_shapes[0] and output_shapes[0] must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        dynamic_shape = {
            'ROW': math.prod(input_shapes[0][:-1]),
            'COL': input_shapes[0][-1],
            'dtype_x': input_dtypes[0],
            'dtype_gamma': input_dtypes[1],
            'dtype_eps': DType.FP32,
            'dtype_rstd': output_dtypes[1]
        }
        return dynamic_shape
