# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any

from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import rms_norm_gated


@op_registry.register(OpType.RmsNormGated, BackendType.THEO)
class TheoRmsNormGated(TheoreticalOperator):
    """RmsNormGated 理论极限模型（移植自 master vector_fused_op/rms_norm_gated.py）。"""

    operator_dsl = rms_norm_gated

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['row', 'col', 'input_dtype']
            missing = [key for key in required_keys if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: inputs dict missing keys: {missing}")
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: outputs len must be 1")
        if len(input_shapes[0]) != 2:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: inputs must be 2D")
        if input_shapes[1] != [input_shapes[0][-1]]:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: weight shape must match hidden dim")
        if input_shapes[2] != input_shapes[0]:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: gate shape must match x shape")
        if output_shapes[0] != input_shapes[0]:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: output shape must match x shape")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            return {
                'ROW': input_dict['row'],
                'COL': input_dict['col'],
                'dtype_x': DType.from_str(input_dict['input_dtype']),
                'dtype_gamma': DType.from_str(input_dict.get('gamma_dtype', input_dict['input_dtype'])),
                'dtype_y': DType.from_str(input_dict.get('output_dtype', input_dict['input_dtype'])),
            }
        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        return {
            'ROW': input_shapes[0][0],
            'COL': input_shapes[0][1],
            'dtype_x': input_dtypes[0],
            'dtype_gamma': input_dtypes[1],
            'dtype_y': output_dtypes[0],
        }
