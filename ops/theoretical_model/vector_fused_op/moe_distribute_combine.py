# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype_x, dtype_y = T.define_symbol(4)


def moe_distribute_combine(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    scale: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    bias: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    """
    MoEDistributeCombine 理论极限 DSL 实现

    y = x * scale + bias
    """
    x_scaled = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)

    T.TensorOp.mul(x_scaled, x, scale)
    T.TensorOp.add(out, x_scaled, bias)
    T.TensorOp.store(out)


@op_registry.register(OpType.MoeDistributeCombineV2, BackendType.THEO)
class TheoMoeDistributeCombine(TheoreticalOperator):
    operator_dsl = moe_distribute_combine

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoMoeDistributeCombine.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(
                f"[TheoOp.{TheoMoeDistributeCombine.op_name}]: inputs len must be 3"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[TheoOp.{TheoMoeDistributeCombine.op_name}]: outputs len must be 1"
            )
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[TheoOp.{TheoMoeDistributeCombine.op_name}]: input and output shape must be equal"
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
