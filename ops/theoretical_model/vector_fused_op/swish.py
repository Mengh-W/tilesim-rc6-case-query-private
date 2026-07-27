# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype = T.define_symbol(3)


def swish(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    one: Tensor(shape=[1], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    """
    Swish 理论极限 DSL 实现

    Swish(x) = x / (1 + exp(-x))
    """
    exp_x = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    exp_neg_x = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    one_bc = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    one_plus_exp = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.exp(exp_x, x)
    T.TensorOp.broadcast(one_bc, one)
    T.TensorOp.div(exp_neg_x, one_bc, exp_x)
    T.TensorOp.add(one_plus_exp, exp_neg_x, one_bc)
    T.TensorOp.div(out, x, one_plus_exp)
    T.TensorOp.store(out)


class TheoSwish(TheoreticalOperator):
    operator_dsl = swish

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoSwish.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 2:
            raise ValueError(f"[TheoOp.{TheoSwish.op_name}]: inputs len must be 2")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoSwish.op_name}]: outputs len must be 1")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[TheoOp.{TheoSwish.op_name}]: input and output shape must be equal"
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
            "COL": input_shapes[0][1],
            "dtype": input_dtypes[0],
        }
