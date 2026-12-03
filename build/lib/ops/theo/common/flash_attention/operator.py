# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import flash_attention

@op_registry.register(OpType.FlashAttention, BackendType.THEO)
class TheoFlashAttention(TheoreticalOperator):
    operator_dsl = flash_attention

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoFlashAttention.op_name}]: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoFlashAttention.op_name}]: outputs len must be 1")

        # S1轴相等
        if input_shapes[0][0] != output_shapes[0][0]:
            raise ValueError(f"[TheoOp.{TheoFlashAttention.op_name}]: S1 must be equal")

        # S2轴相等
        if input_shapes[1][1] != input_shapes[2][0]:
            raise ValueError(f"[TheoOp.{TheoFlashAttention.op_name}]: S2 must be equal")

        # D1轴相等
        if input_shapes[0][1] != input_shapes[1][0]:
            raise ValueError(f"[TheoOp.{TheoFlashAttention.op_name}]: D1 must be equal")

        # D2轴相等
        if input_shapes[2][1] != output_shapes[0][1]:
            raise ValueError(f"[TheoOp.{TheoFlashAttention.op_name}]: D2 must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        dynamic_shape = {
            'S1': self.op_input.input_shapes[0][0],
            'S2': self.op_input.input_shapes[1][1],
            'D1': self.op_input.input_shapes[0][1],
            'D2': self.op_input.input_shapes[2][1],
            'dtype': self.op_input.input_dtypes[0],
        }
        return dynamic_shape
