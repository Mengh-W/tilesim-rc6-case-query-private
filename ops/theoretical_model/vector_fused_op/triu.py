# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

M1 = M2 = 128
N1 = N2 = 64
dtype = DType.FP32
mem_loc = MemLoc.GM


def triu(
    src1: Tensor(shape=[M1, N1], dtype=dtype, mem_loc=mem_loc),
    output: Tensor(shape=[M2, N2], dtype=dtype, mem_loc=mem_loc),
):
    """
    triu算子DSL实现
    Args:
        src1:
        output:

    Returns:

    """
    # 用一半来代替，不太tile级别不太好实现，或者是按行循环？
    half_zero = Tensor(
        shape=[M1, N1 // 2], dtype=dtype, mem_loc=mem_loc
    )  # register Level但是没找和合适的
    half_src1 = Tensor(shape=[M1, N1 // 2], dtype=dtype, mem_loc=MemLoc.GM)  #
    half_src1_out = Tensor(shape=[M1, N1 // 2], dtype=dtype, mem_loc=MemLoc.UB)
    output_ub = Tensor(shape=[M2, N2], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.duplicate(half_zero)  # 寄存器级别的
    T.TensorOp.null_op(half_src1_out, half_src1)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.Triu, BackendType.THEO)
class TheoTriu(TheoreticalOperator):
    operator_dsl = triu

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"m1", "n1", "m2", "n2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.triu]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoTriu.op_name}]: inputs len must be 1")

        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoTriu.op_name}]: outputs len must be 1")

        for shape in input_shapes:
            if len(shape) != 2:
                raise ValueError(f"[TheoOp.{TheoTriu.op_name}]: input dim must be 2")
            if shape[0] != output_shapes[0][0] and shape[0] != 1:
                raise ValueError(
                    f"[TheoOp.{TheoTriu.op_name}]: input dim0 not match output"
                )
            if shape[1] != output_shapes[0][1] and shape[1] != 1:
                raise ValueError(
                    f"[TheoOp.{TheoTriu.op_name}]: input diM1 not match output"
                )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "M1": int(input_dict["m1"]),
                "N1": int(input_dict["n1"]),
                "M2": int(input_dict["m2"]),
                "N2": int(input_dict["n2"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
                "mem_loc": MemLoc.GM,
            }

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        dynamic_shape = {
            "M1": input_shapes[0][0],
            "N1": input_shapes[0][1],
            "M2": output_shapes[0][0],
            "N2": output_shapes[0][1],
            "dtype": self.op_input.input_dtypes[0],
            "mem_loc": MemLoc.GM,
        }

        return dynamic_shape
