# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

m1, n1, m2, n2, d_type = T.define_symbol(5)


def theo_gelu(
    src1: Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM),
    output: Tensor(shape=[m2, n2], dtype=d_type, mem_loc=MemLoc.GM),
):
    """
    GeLU算子DSL实现
    Args:
        src1:
        output:

    Returns:

    """
    x_square = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)
    x_cube = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)
    s_mul_x_cube = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)
    add_result = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)
    y = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)
    exp_y = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)
    s_add_exp_y = Tensor(shape=[m1, n1], dtype=d_type, mem_loc=MemLoc.GM)

    T.TensorOp.mul(x_square, src1, src1)  # 公式 input_x^2, x_square = input_x^2
    T.TensorOp.mul(
        x_cube, x_square, src1
    )  # 公式 input_x^3, x_cube = x_square * input_x
    T.TensorOp.mul(
        s_mul_x_cube, x_cube, x_cube
    )  # 公式 0.044715 * input_x^3, s_mul_x_cube= scalar * x_cube
    T.TensorOp.add(
        add_result, src1, s_mul_x_cube
    )  # 公式 input_x + 0.044715 * input_x^3,
    T.TensorOp.mul(
        y, src1, add_result
    )  # 公式 y = (input_x + 0.044715 * input_x^3) * (-2) * (np.sqrt(2/np.pi)
    T.TensorOp.mul(exp_y, y)  # e(y)
    T.TensorOp.add(s_add_exp_y, exp_y, exp_y)  # 公式 1 + e(y)
    T.TensorOp.div(output, src1, s_add_exp_y)  # 公式 input_x / (1 + e(y))
    T.TensorOp.store(output)


@op_registry.register(OpType.Gelu, BackendType.THEO)
class TheoGelu(TheoreticalOperator):
    operator_dsl = theo_gelu

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = ["row", "col"]
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoGelu.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) > 2:
            raise ValueError("[TheoOp.gelu]: inputs len must be <= 2")

        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.gelu]: outputs len must be 1")

        if input_shapes[0] != output_shapes[0]:
            raise ValueError("[TheoOp.gelu]: input dim not match output")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "m1": input_dict["row"],
                "n1": input_dict["col"],
                "m2": input_dict["row"],
                "n2": input_dict["col"],
                # input_dict 不携带精度信息, 与原实现的 FP32 常量保持一致
                "d_type": DType.FP32,
            }

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            "m1": input_shapes[0][0],
            "n1": input_shapes[0][1],
            "m2": output_shapes[0][0],
            "n2": output_shapes[0][1],
            "d_type": self.op_input.input_dtypes[0],
        }

        return dynamic_shape
