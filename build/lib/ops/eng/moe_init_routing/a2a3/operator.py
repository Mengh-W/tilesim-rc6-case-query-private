# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.arch import ArchName, BuiltinHardwareTarget
from core.common.entity import MemLoc, DType, OpType, BackendType
from core.common.op_registry import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.moe_init_routing.a2a3.dsl import moe_init_routing_l0



@op_registry.register(OpType.MoeInitRouting, BackendType.ENG)
class EngMoeInitRouting(EngineeringOperator):
    """MoeInitRoutingV2 算子的工程表示（简化近似）"""

    operator_dsl = moe_init_routing_l0


    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "num_experts", "input_dtype", "index_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngMoeInitRouting.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 2:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: inputs len must be 2"
            )
        if len(output_shapes) != 4:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: outputs len must be 4"
            )

        row = math.prod(input_shapes[0][:-1])
        col = input_shapes[0][-1]
        idx_shape = input_shapes[1]
        idx_row = idx_shape[0] if len(idx_shape) == 1 else math.prod(idx_shape[:-1])
        if idx_row != row:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expertIdx row {idx_row} must match x row {row}"
            )
        if output_shapes[0] != [row, col]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedXOut shape {output_shapes[0]} must be [{row}, {col}]"
            )
        if output_shapes[1] not in ([row], [row, 1]):
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedRowIdxOut shape {output_shapes[1]} must be [{row}] or [{row}, 1]"
            )
        if self.op_input.output_dtypes[0] != self.op_input.input_dtypes[0]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedXOut dtype must match x dtype"
            )
        if self.op_input.output_dtypes[1] != self.op_input.input_dtypes[1]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expandedRowIdxOut dtype must match expertIdx dtype"
            )
        if self.op_input.output_dtypes[2] != self.op_input.input_dtypes[1]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expertTokensCountOrCumsumOut dtype must match expertIdx dtype"
            )
        if self.op_input.output_dtypes[3] != self.op_input.input_dtypes[1]:
            raise ValueError(
                f"[EngOp.{EngMoeInitRouting.op_name}]: expertTokensBeforeCapacityOut dtype must match expertIdx dtype"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            num_experts = int(input_dict["num_experts"])
            dtype_x_val = DType.from_str(input_dict["input_dtype"])
            dtype_idx_val = DType.from_str(input_dict["index_dtype"])
            dtype_y_val = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes

            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            num_experts = self.op_input.output_shapes[2][0]
            dtype_x_val = input_dtypes[0]
            dtype_y_val = self.op_input.output_dtypes[0]
            dtype_idx_val = input_dtypes[1]

        tile_m = max(1, 13000 // col)

        return {
            "ROW": row,
            "COL": col,
            "TM": tile_m,
            "NUM_EXPERTS": num_experts,
            "dtype_x": dtype_x_val,
            "dtype_idx": dtype_idx_val,
            "dtype_y": dtype_y_val,
            "dtype_rowidx": self.op_input.output_dtypes[1],
        }


if __name__ == "__main__":
    input_shapes = [[32, 128], [32]]
    output_shapes = [[32, 128], [32], [8], [8]]
    input_dtypes = [DType.FP16.name, DType.INT32.name]
    output_dtypes = [DType.FP16.name, DType.INT32.name, DType.INT32.name, DType.INT32.name]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B1, aiv_core_num=48),
    }

    op_input_obj = EngMoeInitRouting.op_input_convert(op_input)
    res = EngMoeInitRouting(op_input_obj).run()

    res.print_format()
