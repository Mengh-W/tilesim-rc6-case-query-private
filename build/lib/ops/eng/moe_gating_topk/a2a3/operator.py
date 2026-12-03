# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import DType
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.moe_gating_topk.a2a3.dsl import moe_gating_topk_l0



class EngMoeGatingTopK(EngineeringOperator):
    """MoeGatingTopK 算子的工程表示"""

    operator_dsl = moe_gating_topk_l0


    def _input_check(self):
        self._check_dense_tensors()
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngMoeGatingTopK.op_name}]: missing required input_dict key '{key}'"
                    )
            bias_shape = self.op_input.input_dict.get('bias_shape')
            if bias_shape is not None and bias_shape != [self.op_input.input_dict['col']]:
                raise ValueError('MoeGatingTopK bias must have shape [expert_count]')
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) not in (1, 2):
            raise ValueError(
                f"[EngOp.{EngMoeGatingTopK.op_name}]: inputs len must be 1 or 2 (x, biasOptional)"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngMoeGatingTopK.op_name}]: outputs len must be 1"
            )

        if len(input_shapes[0]) != 2:
            raise ValueError('MoeGatingTopK x must have shape [tokens, experts]')
        if len(input_shapes) == 2 and input_shapes[1] != [input_shapes[0][-1]]:
            raise ValueError('MoeGatingTopK bias must have shape [expert_count]')
        if any(dtype not in (DType.FP16, DType.BF16, DType.FP32) for dtype in self.op_input.input_dtypes):
            raise ValueError('MoeGatingTopK inputs require FP16, BF16 or FP32')

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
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
            "HAS_BIAS": (input_dict.get('bias_shape') is not None if input_dict
                         else len(self.op_input.input_shapes) == 2),
            "dtype_bias": (DType.from_str(input_dict.get('bias_dtype', input_dict['input_dtype']))
                           if input_dict else self.op_input.input_dtypes[-1]),
        }


if __name__ == "__main__":
    input_shapes = [[32, 128]]
    output_shapes = [[32, 128]]
    input_dtypes = [DType.FP16.name]
    output_dtypes = [DType.FP16.name]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngMoeGatingTopK.op_input_convert(op_input)
    res = EngMoeGatingTopK(op_input_obj).run()

    res.print_format()
