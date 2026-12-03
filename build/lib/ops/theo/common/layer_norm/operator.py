# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import layer_norm

M1 = M2 = M3 = M4 = 128

N1 = N2 = N3 = N4 = 64

@op_registry.register(OpType.LayerNorm, BackendType.THEO)
class TheoLayerNorm(TheoreticalOperator):
    operator_dsl = layer_norm

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: inputs len must be 3")

        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: outputs len must be 1")
        for shape in input_shapes:
            if len(shape) != 2:
                raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: input dim must be 2")
            if shape[0] != output_shapes[0][0] and shape[0] != 1:
                raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: input dim0 not match output")
            if shape[1] != output_shapes[0][1] and shape[1] != 1:
                raise ValueError(f"[TheoOp.{TheoLayerNorm.op_name}]: input dim1 not match output")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            'M1': input_shapes[0][0],
            'N1': input_shapes[0][1],
            'M2': input_shapes[1][0],
            'N2': input_shapes[1][1],
            'M3': input_shapes[2][0],
            'N3': input_shapes[2][1],
            'M4': output_shapes[0][0],
            'N4': output_shapes[0][1],
            'dtype': self.op_input.input_dtypes[0],
            'mem_loc': MemLoc.GM,
        }

        return dynamic_shape
