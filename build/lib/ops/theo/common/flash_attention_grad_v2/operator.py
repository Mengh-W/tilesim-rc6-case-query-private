# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import flash_attention_grad

@op_registry.register(OpType.FlashAttentionGrad, BackendType.THEO)
class TheoFlashAttentionGrad(TheoreticalOperator):
    operator_dsl = flash_attention_grad

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 5:
            raise ValueError(f"[TheoOp.{TheoFlashAttentionGrad.op_name}]: inputs len must be 5")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoFlashAttentionGrad.op_name}]: outputs len must be 1")
        dy, attn, q, k, v = input_shapes
        out = output_shapes[0]
        if dy[0] != q[0] or attn[0] != q[0]:
            raise ValueError("input shape S1 not match")
        if dy[1] != v[0] or attn[1] != dy[1]:
            raise ValueError("input shape D2 not match")
        if q[1] != k[0]:
            raise ValueError("input shape D not match")
        if k[1] != v[1]:
            raise ValueError("input shape S2 not match")
        if out != [k[1], dy[1]]:
            raise ValueError("output shape must be [S2, D2]")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        dynamic_shape = {
            'S1': self.op_input.input_shapes[0][0],
            'S2': self.op_input.input_shapes[3][1],
            'D1': self.op_input.input_shapes[2][1],
            'D2': self.op_input.input_shapes[0][1],
            'dtype': self.op_input.input_dtypes[0],
            'mem_loc': MemLoc.GM,
        }
        return dynamic_shape
