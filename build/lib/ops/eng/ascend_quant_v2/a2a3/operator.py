# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.ascend_quant_v2.a2a3.dsl import ascend_quant_l0



@op_registry.register(OpType.AscendQuantV2, BackendType.ENG)
class EngAscendQuantV2(EngineeringOperator):
    """AscendQuantV2 算子的工程表示"""

    operator_dsl = ascend_quant_l0


    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngAscendQuantV2.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: inputs len must be 3"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: outputs len must be 1"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        if col != input_shapes[1][0]:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: scale shape {input_shapes[1]} is not compatible with input shape {input_shapes[0]}"
            )
        if col != input_shapes[2][0]:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: offset shape {input_shapes[2]} is not compatible with input shape {input_shapes[0]}"
            )
        if self.op_input.input_dtypes[1] != DType.FP32:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: scale dtype must be FP32"
            )
        if self.op_input.input_dtypes[2] != DType.FP32:
            raise ValueError(
                f"[EngOp.{EngAscendQuantV2.op_name}]: offset dtype must be FP32"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            if self.op_input.output_dtypes is not None:
                dtype_y_val = self.op_input.output_dtypes[0]
            else:
                dtype_y_val = DType.from_str(input_dict.get("output_dtype", "INT8"))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            output_dtypes = self.op_input.output_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = output_dtypes[0]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
            "HAS_OFFSET": int(input_dict.get("has_offset", 1)) if input_dict else 1,
            "SQRT_MODE": int(input_dict.get("sqrt_mode", 0)) if input_dict else 0,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [128], [128]]
    output_shapes = [[32, 128]]
    input_dtypes = [DType.FP16.name, DType.FP32.name, DType.FP32.name]
    output_dtypes = [DType.INT8.name]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngAscendQuantV2.op_input_convert(op_input)
    res = EngAscendQuantV2(op_input_obj).run()

    res.print_format()
