# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import theo_gelu

@op_registry.register(OpType.Gelu, BackendType.THEO)
class TheoGelu(TheoreticalOperator):
    operator_dsl = theo_gelu

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ["row", "col"]
            for key in required_keys:
                if key not in input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoGelu.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) > 2:
            raise ValueError("[TheoOp.gelu]: inputs len must be <= 2")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.gelu]: outputs len must be 1")

        for shape in input_shapes:
            if len(shape) != 2:
                raise ValueError("[TheoOp.gelu]: input dim must be 2")
            if shape[0] != output_shapes[0][0] or shape[1] != output_shapes[0][1]:
                raise ValueError("[TheoOp.gelu]: input dim not match output")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            # input_dict 不携带精度信息, 按 FP32 计价（master 同款）
            return {
                'm1': input_dict["row"],
                'n1': input_dict["col"],
                'm2': input_dict["row"],
                'n2': input_dict["col"],
                'd_type': DType.FP32,
            }

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            'm1': input_shapes[0][0],
            'n1': input_shapes[0][1],
            'm2': output_shapes[0][0],
            'n2': output_shapes[0][1],
            'd_type': self.op_input.input_dtypes[0],
        }

        return dynamic_shape
