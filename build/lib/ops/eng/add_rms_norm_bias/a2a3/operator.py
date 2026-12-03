# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.add_rms_norm_bias.a2a3.dsl import add_rms_norm_bias_l0


        
        

@op_registry.register(OpType.AddRmsNormBias, BackendType.ENG)
class EngAddRmsNormBias(EngineeringOperator):
    """AddRmsNormBias 算子的工程表示"""

    operator_dsl = add_rms_norm_bias_l0


    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngAddRmsNormBias.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 5:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: inputs len must be 5"
            )
        if len(output_shapes) != 2:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: outputs len must be 2"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        if input_shapes[0][:-1] != input_shapes[1][:-1] or input_shapes[0][-1] != input_shapes[1][-1]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: input shapes {input_shapes[0]} and {input_shapes[1]} must have the same shape"
            )
        if col != input_shapes[2][0]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: bias shape {input_shapes[2]} is not compatible with input shape {input_shapes[0]}"
            )
        if col != input_shapes[4][0]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormBias.op_name}]: gamma shape {input_shapes[4]} is not compatible with input shape {input_shapes[0]}"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            dtype_x = DType.from_str(input_dict["input_dtype"])
            dtype_gamma = DType.from_str(input_dict.get("gamma_dtype", input_dict["input_dtype"]))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x = input_dtypes[0]
            dtype_gamma = input_dtypes[4]

        if col == 1536:
            tile_m = 8
        elif col == 128:
            tile_m = 95
        else:
            tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "dtype_x": dtype_x,
            "dtype_gamma": dtype_gamma,
            "dtype_eps": DType.FP32,
            "dtype_rstd": DType.FP32
        }


if __name__ == "__main__":
    input_shapes = [[1, 20, 1024, 128], [1, 20, 1024, 128], [128], [1], [128]]
    output_shapes = [[1, 20, 1024, 128], [1, 20, 1024, 1]]
    input_dtypes = ["FLOAT", "FLOAT", "FLOAT", "FLOAT", "FLOAT"]
    output_dtypes = ["FLOAT", "FLOAT"]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngAddRmsNormBias.op_input_convert(op_input)
    res = EngAddRmsNormBias(op_input_obj).run()

    res.print_format()
