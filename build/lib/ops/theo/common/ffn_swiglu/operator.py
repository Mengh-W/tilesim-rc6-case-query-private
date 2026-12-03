# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import ffn_swiglu

@op_registry.register(OpType.FfnSwiglu, BackendType.THEO)
class TheoSwiGLUFFN(TheoreticalOperator):
    operator_dsl = ffn_swiglu

    def _input_check(self):
        s = self.op_input.input_shapes
        o = self.op_input.output_shapes
        if len(s) != 4:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: inputs len must be 4 (x, W_gate, W_up, W_down)")
        if len(o) != 1:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: outputs len must be 1")
        if s[0][0] != o[0][0]:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: SEQ mismatch")
        if s[3][1] != o[0][1]:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: HIDDEN mismatch")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        s = self.op_input.input_shapes
        return {
            'SEQ': s[0][0],
            'HIDDEN': s[0][1],
            'INTER': s[1][1],
            'dtype_x': self.op_input.input_dtypes[0],
            'dtype_w': self.op_input.input_dtypes[1],
        }
