# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import theo_equal

@op_registry.register(OpType.Equal, BackendType.THEO)
class TheoEqual(TheoreticalOperator):
    operator_dsl = theo_equal

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.equal]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.equal]: outputs len must be 1")

        for shape in input_shapes:
            if len(shape) != 2:
                raise ValueError("[TheoOp.equal]: input dim must be 2")
            if shape[0] != output_shapes[0][0]:
                raise ValueError("[TheoOp.equal]: input dim0 not match output")
            if shape[1] != output_shapes[0][1]:
                raise ValueError("[TheoOp.equal]: input dim1 not match output")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            'm1': input_shapes[0][0],
            'n1': input_shapes[0][1],
            'm2': output_shapes[0][0],
            'n2': output_shapes[0][1],
            'dtype': self.op_input.input_dtypes[0],
            'out_dtype': self.op_input.output_dtypes[0],
        }
        return dynamic_shape
