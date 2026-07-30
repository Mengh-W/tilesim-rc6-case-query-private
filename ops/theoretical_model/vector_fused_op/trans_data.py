# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
import math
from typing import Any

from core.common import OpType, BackendType, MemLoc
from core.common import op_registry
from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

INPUT_SIZE, OUTPUT_SIZE, dtype = T.define_symbol(3)


def trans_data(
    src: Tensor(shape=[INPUT_SIZE], dtype=dtype, mem_loc=MemLoc.GM),
    output: Tensor(shape=[OUTPUT_SIZE], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Convert tensor data layout through a vector transpose/reorder."""
    output_ub = Tensor(shape=[OUTPUT_SIZE], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.transpose(output_ub, src)
    T.TensorOp.store(output_ub)


@op_registry.register(OpType.TransData, BackendType.THEO)
class TheoTransData(TheoreticalOperator):
    operator_dsl = trans_data

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"total_elements", "output_elements", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.trans_data]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 1:
            raise ValueError("[TheoOp.trans_data]: inputs len must be 1")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.trans_data]: outputs len must be 1")
        if math.prod(input_shapes[0]) != math.prod(output_shapes[0]):
            raise ValueError(
                "[TheoOp.trans_data]: input and output sizes must be equal"
            )
        if self.op_input.input_dtypes[0] != self.op_input.output_dtypes[0]:
            raise ValueError(
                "[TheoOp.trans_data]: input and output dtypes must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "INPUT_SIZE": int(input_dict["total_elements"]),
                "OUTPUT_SIZE": int(input_dict["output_elements"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        return {
            "INPUT_SIZE": math.prod(self.op_input.input_shapes[0]),
            "OUTPUT_SIZE": math.prod(self.op_input.output_shapes[0]),
            "dtype": self.op_input.input_dtypes[0],
        }
