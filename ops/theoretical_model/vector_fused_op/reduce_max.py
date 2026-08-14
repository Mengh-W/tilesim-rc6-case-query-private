# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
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


def reduce_max_basic(
    src: Tensor(shape=[d1, d2], dtype=d_type, mem_loc=mem_loc),
    dst: Tensor(shape=[d1, 1], dtype=d_type, mem_loc=mem_loc),
):
    """
    ReduceMax 算子DSL实现

    沿 axis=1 归约 [d1, d2] -> [d1, 1]：d1 条相互独立的、长度为 d2 的归约，
    直接交给 reduce_max 成本模型按 independent_reductions 拆行计费。
    """
    src_ub = Tensor(shape=[d1, d2], dtype=d_type, mem_loc=MemLoc.UB)
    dst_ub = Tensor(shape=[d1, 1], dtype=d_type, mem_loc=MemLoc.UB)

    T.TensorOp.tensor_move(src_ub, src)
    T.TensorOp.reduce_max(
        dst_ub,
        src_ub,
        config={"reduce_axis": 1, "independent_reductions": True},
    )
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
            "d_type": self.op_input.input_dtypes[0],
            "mem_loc": MemLoc.GM,
        }

        return dynamic_shape
