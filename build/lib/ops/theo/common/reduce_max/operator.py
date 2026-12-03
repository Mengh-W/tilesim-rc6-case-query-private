# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from dataclasses import dataclass, field
from typing import Any
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import reduce_max_basic

@dataclass
class ReduceExtraParam(OperatorExtraParam):
    reduce_axis: list[int] = field(default_factory=list)

@op_registry.register(OpType.ReduceMax, BackendType.THEO)
class TheoReduceMax(TheoreticalOperator):
    operator_dsl = reduce_max_basic
    extra_param_class = ReduceExtraParam

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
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
            raise ValueError("[TheoOp.reduce_max]: reduce_axis must have at least one element")

        e = int(256 / self.op_input.input_dtypes[0].size)
        dynamic_shape = {
            "d1": int(a_axis),
            "d2": r_axis,
            "r": math.ceil(r_axis / e),
            "e": e,
            "d_type": self.op_input.input_dtypes[0],
            "mem_loc": MemLoc.GM,
        }

        return dynamic_shape
