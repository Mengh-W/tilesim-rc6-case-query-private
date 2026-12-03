# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any
from dataclasses import dataclass

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.concat.a2a3.dsl import concat_l0


@dataclass
class ConcatExtraParam(StrictOperatorExtraParam):
    axis: int | None = None


@op_registry.register(OpType.Concat, BackendType.ENG)
class EngConcat(EngineeringOperator):
    """Concat 算子的工程表示"""

    operator_dsl = concat_l0

    extra_param_class = ConcatExtraParam

    def _input_check(self):
        self._check_dense_tensors()
        named = self.op_input.input_dict
        rank = 2 if named else len(self.op_input.input_shapes[0])
        self._check_last_axis(rank)
        if self.op_input.input_dict:
            required_keys = {"row", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngConcat.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 2:
            raise ValueError(f"[EngOp.{EngConcat.op_name}]: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"[EngOp.{EngConcat.op_name}]: outputs len must be 1")

        if input_shapes[0][:-1] != input_shapes[1][:-1]:
            raise ValueError('Concat non-concatenated dimensions must match')
        if output_shapes[0] != input_shapes[0][:-1] + [input_shapes[0][-1] + input_shapes[1][-1]]:
            raise ValueError('Concat output shape must match concatenated inputs')
        if not (self.op_input.input_dtypes[0] == self.op_input.input_dtypes[1] ==
                self.op_input.output_dtypes[0]):
            raise ValueError('Concat input/output dtypes must match')

        row1 = math.prod(input_shapes[0][:-1])
        row2 = math.prod(input_shapes[1][:-1])
        d1 = input_shapes[0][-1]
        d2 = input_shapes[1][-1]
        out_row = math.prod(output_shapes[0][:-1])

        if row1 != row2:
            raise ValueError(
                f"[EngOp.{EngConcat.op_name}]: input rows must be the same"
            )
        if row1 != out_row or d1 + d2 != output_shapes[0][-1]:
            raise ValueError(
                f"[EngOp.{EngConcat.op_name}]: output row must match input rows"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(self.op_input.input_dict["row"])
            d1 = int(self.op_input.input_dict["d1"])
            d2 = int(self.op_input.input_dict["d2"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            d1 = input_shapes[0][-1]
            d2 = input_shapes[1][-1]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = self.op_input.output_dtypes[0]

        col = d1 + d2
        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "D1": d1,
            "D2": d2,
            "TM": tile_m,
            "dtype_x": dtype_x_val,
            "dtype_y": dtype_y_val,
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [32, 256]]
    output_shapes = [[32, 384]]
    input_dtypes = [DType.FP16.name, DType.FP16.name]
    output_dtypes = [DType.FP16.name]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngConcat.op_input_convert(op_input)
    res = EngConcat(op_input_obj).run()

    res.print_format()
