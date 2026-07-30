# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype = T.define_symbol(3)


def cumsum(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    """
    CumSum 理论极限 DSL 实现（近似）

    使用 reduce_sum + broadcast 近似行内前缀和。
    """
    row_sum = Tensor(shape=[ROW, 1], dtype=dtype, mem_loc=MemLoc.UB)
    row_sum_bc = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.reduce_sum(row_sum, x, config={"reduce_axis": 1})
    T.TensorOp.broadcast(row_sum_bc, row_sum)
    T.TensorOp.mul(out, row_sum_bc, row_sum_bc)
    T.TensorOp.store(out)


@op_registry.register(OpType.Cumsum, BackendType.THEO)
class TheoCumSum(TheoreticalOperator):
    operator_dsl = cumsum

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["row", "col", "input_dtype"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoCumSum.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 2:
            raise ValueError(f"[TheoOp.{TheoCumSum.op_name}]: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoCumSum.op_name}]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[TheoOp.{TheoCumSum.op_name}]: input and output shape must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROW": int(input_dict["row"]),
                "COL": int(input_dict["col"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        return {
            "ROW": input_shapes[0][0],
            "COL": input_shapes[0][-1],
            "dtype": input_dtypes[0],
        }
