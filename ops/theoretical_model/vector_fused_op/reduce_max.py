# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math
from dataclasses import dataclass, field
from typing import Any

from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor


@dataclass
class ReduceExtraParam(OperatorExtraParam):
    reduce_axis: list[int] = field(default_factory=list)


d1, d2 = 128, 128
d_type = DType.FP32
mem_loc = MemLoc.GM
r = 1
e = 64


def reduce_max_basic(
    src: Tensor(shape=[d1, d2], dtype=d_type, mem_loc=mem_loc),
    dst: Tensor(shape=[d1, 1], dtype=d_type, mem_loc=mem_loc),
):
    """
    ReduceSum 算子DSL实现
    Args:
        src:
        dst:
        r:
        e:

    Returns:

    """

    tmp = Tensor(shape=[d1, e], dtype=d_type, mem_loc=MemLoc.UB)
    tmp_output = Tensor(shape=[d1, e], dtype=d_type, mem_loc=MemLoc.UB)
    dst_ub = Tensor(shape=[d1, 1], dtype=d_type, mem_loc=MemLoc.UB)
    for _ in range(r):
        T.TensorOp.view(tmp, src)
        T.TensorOp.max(tmp_output, tmp, tmp_output)

    T.TensorOp.reduce_max(dst_ub, tmp_output, config={"axis": 1})
    T.TensorOp.store(dst_ub)


@op_registry.register(OpType.ReduceMax, BackendType.THEO)
class TheoReduceMax(TheoreticalOperator):
    operator_dsl = reduce_max_basic
    extra_param_class = ReduceExtraParam

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "d1": int(input_dict["non_reduce_elements"]),
                "d2": int(input_dict["reduce_elements"]),
                "r": int(input_dict["reduce_iterations"]),
                "e": int(input_dict["elements_per_iter"]),
                "d_type": DType.from_str(input_dict["input_dtype"]),
                "mem_loc": MemLoc.GM,
            }

        a_axis = 1
        r_axis = 1
        has_r_axis = False
        if len(self.op_input.output_shapes) == 0:
            self.op_input.output_shapes = [self.op_input.input_shapes[-1]]

        param: ReduceExtraParam = self.op_input.param
        if param.reduce_axis is None or len(param.reduce_axis) == 0:
            reduce_axis = [-1]
        else:
            reduce_axis = param.reduce_axis

        for i in reduce_axis:
            r_axis *= self.op_input.input_shapes[0][i]
            has_r_axis = True

        for i in range(len(self.op_input.input_shapes[0])):
            a_axis *= self.op_input.input_shapes[0][i]

        a_axis /= r_axis

        if not has_r_axis:
            raise ValueError(
                "[TheoOp.reduce_max]: reduce_axis must have at least one element"
            )

        dynamic_shape = {
            "d1": int(a_axis),
            "d2": r_axis,
            "r": math.ceil(r_axis / e),
            "e": int(256 / self.op_input.input_dtypes[0].size),
            "d_type": self.op_input.input_dtypes[0],
            "mem_loc": MemLoc.GM,
        }

        return dynamic_shape
