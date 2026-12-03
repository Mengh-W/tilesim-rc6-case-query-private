# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any
from dataclasses import dataclass

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.add.a2a3.dsl import add_l0

@dataclass
class AddExtraParam(StrictOperatorExtraParam):
    alpha: float = 1.0


@op_registry.register(OpType.Add, BackendType.ENG)
class EngAdd(EngineeringOperator):
    """Add 算子的工程表示"""

    operator_dsl = add_l0

    extra_param_class = AddExtraParam

    def _input_check(self):
        self._check_dense_tensors()
        alpha = getattr(self.op_input.param, 'alpha', 1)
        if type(alpha) not in (int, float) or alpha != 1:
            raise ValueError('Add model only supports alpha=1')
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngAdd.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 2:
            raise ValueError(f"[EngOp.{EngAdd.op_name}]: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngAdd.op_name}]: outputs len must be 1")
        if input_shapes[0] != input_shapes[1]:
            raise ValueError(
                f"[EngOp.{EngAdd.op_name}]: input shapes {input_shapes[0]} and {input_shapes[1]} must match"
            )

        if self.op_input.input_dtypes[0] != self.op_input.input_dtypes[1]:
            raise ValueError('Mixed input dtypes are not supported')
        if output_shapes[0] != input_shapes[0]:
            raise ValueError('Add output shape must match its inputs')

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            row = int(self.op_input.input_dict["row"])
            col = int(self.op_input.input_dict["col"])
            dtype_x_val = self.op_input.input_dict["input_dtype"]
            dtype_y_val = self.op_input.input_dict.get(
                "output_dtype", self.op_input.input_dict["input_dtype"]
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = self.op_input.output_dtypes[0]
        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[2048, 1024], [2048, 1024]]
    output_shapes = [[2048, 1024]]
    input_dtypes = [DType.FP16.name, DType.FP16.name]
    output_dtypes = [DType.FP16.name]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngAdd.op_input_convert(op_input)
    res = EngAdd(op_input_obj).run()

    res.print_format()
