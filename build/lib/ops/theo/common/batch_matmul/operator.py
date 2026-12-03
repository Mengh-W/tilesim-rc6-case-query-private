# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import batch_matmul

@op_registry.register(OpType.BatchMatMul, BackendType.THEO)
class TheoBatchMatMul(TheoreticalOperator):
    operator_dsl = batch_matmul

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 2:
            raise ValueError("[TheoOp.batched_matmul]: inputs len must be 3")

        if input_shapes[0][1] != output_shapes[0][1]:
            raise ValueError("[TheoOp.batched_matmul]: input_shapes[0][1] do not match output_shapes[0][1]")
        if input_shapes[0][2] != input_shapes[1][1]:
            raise ValueError("[TheoOp.batched_matmul]: input_shapes[0][1] do not match output_shapes[1][0]")
        if input_shapes[1][2] != output_shapes[0][2]:
            raise ValueError("[TheoOp.batched_matmul]: input_shapes[1][2] do not match output_shapes[0][2]")
        if input_shapes[0][0] != input_shapes[1][0]:
            raise ValueError("[TheoOp.batched_matmul]: input_shapes[0][0] do not match input_shapes[1][0]")
        if input_shapes[0][0] != output_shapes[0][0]:
            raise ValueError("[TheoOp.batched_matmul]: input_shapes[0][0] do not match output_shapes[0][0]")

        if input_shapes[0][0] != input_shapes[1][0] or input_shapes[0][1] != output_shapes[0][1]:
            raise ValueError("[TheoOp.batched_matmul]: unsupported inputs")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            'batch': input_shapes[0][0],
            'M1': input_shapes[0][1],
            'K1': input_shapes[0][2],
            'B2': input_shapes[1][0],
            'K2': input_shapes[1][1],
            'N2': input_shapes[1][2],
            'B3': output_shapes[0][0],
            'M3': output_shapes[0][1],
            'N3': output_shapes[0][2],
            "input_d_type": self.op_input.input_dtypes[0],
            "output_d_type": self.op_input.output_dtypes[0]
        }
        return dynamic_shape
