# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype_x, dtype_gamma, dtype_rstd = T.define_symbol(5)


def add_rms_norm_bias(
    x1: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    x2: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    bias: Tensor(shape=[COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    d_inv: Tensor(shape=[1], dtype=dtype_x, mem_loc=MemLoc.GM),
    gamma: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    y_out: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB),
    rstd_out: Tensor(shape=[COL], dtype=dtype_rstd, mem_loc=MemLoc.UB),
):
    """
    AddRMSNormBias 理论极限 DSL 实现

    y = (x1 + x2 + bias) * gamma / sqrt(var + eps)
    rstd = 1 / sqrt(var + eps)
    """
    x_add = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    x_square = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    reduce_n = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    bc = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    rstd = Tensor(shape=[ROW, 1], dtype=dtype_rstd, mem_loc=MemLoc.UB)

    T.TensorOp.add(x_add, x1, x2)
    T.TensorOp.add(x_add, x_add, bias)
    T.TensorOp.mul(x_square, x_add, x_add)
    T.TensorOp.reduce_sum(reduce_n, x_square, config={"reduce_axis": 1})
    T.TensorOp.mul(reduce_n, reduce_n, d_inv)
    T.TensorOp.sqrt(rstd, reduce_n)
    T.TensorOp.store(rstd_out)

    T.TensorOp.div(reduce_n, d_inv, reduce_n)
    T.TensorOp.broadcast(bc, reduce_n)
    T.TensorOp.mul(x_square, bc, x_add)
    T.TensorOp.mul(y_out, x_square, gamma)
    T.TensorOp.store(y_out)


@op_registry.register(OpType.AddRmsNormBias, BackendType.THEO)
class TheoAddRmsNormBias(TheoreticalOperator):
    operator_dsl = add_rms_norm_bias

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "row",
                "col",
                "input_dtype",
                "gamma_dtype",
                "rstd_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoAddRmsNormBias.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 5:
            raise ValueError(
                f"[TheoOp.{TheoAddRmsNormBias.op_name}]: inputs len must be 5"
            )
        if len(output_shapes) != 2:
            raise ValueError(
                f"[TheoOp.{TheoAddRmsNormBias.op_name}]: outputs len must be 2"
            )
        if input_shapes[0] != input_shapes[1]:
            raise ValueError(
                f"[TheoOp.{TheoAddRmsNormBias.op_name}]: x1 and x2 shape must match"
            )
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(
                f"[TheoOp.{TheoAddRmsNormBias.op_name}]: y_out shape must match input"
            )
        if input_shapes[2][0] != input_shapes[0][1]:
            raise ValueError(
                f"[TheoOp.{TheoAddRmsNormBias.op_name}]: bias shape mismatch"
            )
        if input_shapes[4][0] != input_shapes[0][1]:
            raise ValueError(
                f"[TheoOp.{TheoAddRmsNormBias.op_name}]: gamma shape mismatch"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROW": int(input_dict["row"]),
                "COL": int(input_dict["col"]),
                "dtype_x": DType.from_str(input_dict["input_dtype"]),
                "dtype_gamma": DType.from_str(input_dict["gamma_dtype"]),
                "dtype_rstd": DType.from_str(input_dict["rstd_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        return {
            "ROW": input_shapes[0][0],
            "COL": input_shapes[0][1],
            "dtype_x": input_dtypes[0],
            "dtype_gamma": input_dtypes[4],
            "dtype_rstd": output_dtypes[1],
        }
