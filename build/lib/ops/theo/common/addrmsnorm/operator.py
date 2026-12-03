# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import theo_addrmsnorm

@op_registry.register(OpType.AddRmsNorm, BackendType.THEO)
class TheoAddRmsNorm(TheoreticalOperator):
    operator_dsl = theo_addrmsnorm

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError("[TheoOp.addrmsnorm]: inputs len must be 2")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.addrmsnorm]: outputs len must be 1")

        if len(input_shapes[0]) != 2 or len(input_shapes[1]) != 2:
            raise ValueError("[TheoOp.addrmsnorm]: input0 and input1 len must be 2")

        if input_shapes[0][0] != 1 or input_shapes[1][0] != 1:
            raise ValueError("[TheoOp.addrmsnorm]: input[0][0] and input[1][0] must be 2")

        if input_shapes[0][1] != input_shapes[2][0] or input_shapes[1][1] != input_shapes[2][0]:
            raise ValueError("[TheoOp.addrmsnorm]: input[0][1] , input[1][1] and input[2][0] must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            'M1': input_shapes[0][0],
            'N1': input_shapes[0][1],
            'M2': input_shapes[1][0],
            'N2': input_shapes[1][1],
            'N3': input_shapes[2][0],
            'M4': output_shapes[0][0],
            'N4': output_shapes[0][1],
            'd_type': self.op_input.input_dtypes[0],
        }
        return dynamic_shape
