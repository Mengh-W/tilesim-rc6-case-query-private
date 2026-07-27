# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype_x, dtype_y = T.define_symbol(4)


def dynamic_quant(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[ROW, 1], dtype=dtype_y, mem_loc=MemLoc.GM),
    y: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.GM),
):
    """
    DynamicQuant 算子 DSL 实现

    scale = max(abs(x))  (axis=1)
    y = x / scale
    """
    x_abs = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    row_max = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    scale_ub = Tensor(shape=[ROW, 1], dtype=dtype_y, mem_loc=MemLoc.UB)
    bc = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    y_fp = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    y_ub = Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB)

    T.TensorOp.abs(x_abs, x)
    T.TensorOp.reduce_max(row_max, x_abs, config={"reduce_axis": 1})
    T.TensorOp.broadcast(bc, row_max)
    T.TensorOp.div(y_fp, x, bc)
    T.TensorOp.cast(y_ub, y_fp)
    T.TensorOp.cast(scale_ub, row_max)
    T.TensorOp.store(y_ub)
    T.TensorOp.store(scale_ub)


@op_registry.register(OpType.DynamicQuant, BackendType.THEO)
class TheoDynamicQuant(TheoreticalOperator):
    operator_dsl = dynamic_quant

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["row", "col", "input_dtype"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoDynamicQuant.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 1:
            raise ValueError(
                f"[TheoOp.{TheoDynamicQuant.op_name}]: inputs len must be 1"
            )
        if len(output_shapes) != 2:
            raise ValueError(
                f"[TheoOp.{TheoDynamicQuant.op_name}]: outputs len must be 2"
            )

        row = input_shapes[0][0]
        col = input_shapes[0][1]
        scale_shape = output_shapes[0]
        y_shape = output_shapes[1]
        out_row = output_shapes[0][0]
        out_col = output_shapes[0][1]
        if out_row != row or out_col != 1:
            raise ValueError(
                f"[TheoOp.{TheoDynamicQuant.op_name}]: scale shape {scale_shape} is not compatible with input shape {input_shapes[0]}"
            )
        if y_shape != [row, col]:
            raise ValueError(
                f"[TheoOp.{TheoDynamicQuant.op_name}]: output y shape {y_shape} is not compatible with input shape {input_shapes[0]}"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROW": int(input_dict["row"]),
                "COL": int(input_dict["col"]),
                "dtype_x": DType.from_str(input_dict["input_dtype"]),
                "dtype_y": DType.from_str(
                    input_dict.get("output_dtype", input_dict["input_dtype"])
                ),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        return {
            "ROW": input_shapes[0][0],
            "COL": input_shapes[0][1],
            "dtype_x": input_dtypes[0],
            "dtype_y": output_dtypes[0],
        }
