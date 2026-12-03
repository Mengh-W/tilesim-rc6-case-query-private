# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import theo_greater_equal

@op_registry.register(OpType.GreaterEqual, BackendType.THEO)
class TheoGreaterEqual(TheoreticalOperator):
    operator_dsl = theo_greater_equal

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.greaterequal]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.greaterequal]: outputs len must be 1")

        for i, shape in enumerate(input_shapes[0]):
            if shape != output_shapes[0][i]:
                raise ValueError(f"[TheoOp.greaterequal]: input dim{i} not match output")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            'a': math.prod(input_shapes[0]),
            'b': math.prod(output_shapes[0]),
            'dtype': self.op_input.input_dtypes[0],
            'out_dtype': self.op_input.output_dtypes[0],
        }
        return dynamic_shape
