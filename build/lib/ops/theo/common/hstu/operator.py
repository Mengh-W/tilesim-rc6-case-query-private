# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

import math
from dataclasses import dataclass, field
from typing import Any
from core.common.sequence import generate_sequence_lengths_truncated
from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import hstu

@dataclass
class HSTUExtraParam(OperatorExtraParam):
    actual_seq_len: list[int] = field(default_factory=list)
    dist_param: list[float] = field(default_factory=list)

@op_registry.register(OpType.HstuDenseForwardFuxi, BackendType.THEO)
class TheoHstu(TheoreticalOperator):
    operator_dsl = hstu
    extra_param_class = HSTUExtraParam

    def _input_check(self):
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) < 3:
            raise ValueError(f"[TheoOp.{TheoHstu.op_name}]: inputs len must be >= 3")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoHstu.op_name}]: outputs len must be 1")

            # S1轴相等
        if input_shapes[0][0] != output_shapes[0][0]:
            raise ValueError(f"[TheoOp.{TheoHstu.op_name}]: S1 must be equal")

    def _dynamic_shape_assign(self) -> dict[str, Any]:

        layout_format = self.op_input.layout_format
        b = self.op_input.input_shapes[0][1]
        total_seq_len = b * self.op_input.input_shapes[0][0]

        param: HSTUExtraParam = self.op_input.param

        if layout_format == 'jagged':

            if param.actual_seq_len is not None:
                actual_seq_len = param.actual_seq_len
            else:
                if param.dist_param is not None:
                    max_seq_len, mean, std, min_seq_len = param.dist_param
                else:
                    max_seq_len = self.op_input.input_shapes[0][0]
                    min_seq_len = 0
                    mean = math.ceil(0.9 * max_seq_len)
                    # 95%分位
                    std = (max_seq_len - min_seq_len) / 6
                actual_seq_len = generate_sequence_lengths_truncated(b, mean, std, min_seq_len, max_seq_len)

            total_seq_len = sum(actual_seq_len)

        dynamic_shape = {
            'S1': total_seq_len,
            'S2': self.op_input.input_shapes[1][0],
            'D1': self.op_input.input_shapes[0][2],
            'D2': self.op_input.input_shapes[2][2],
            'dtype': self.op_input.input_dtypes[0],
            'mem_loc': MemLoc.GM,
        }

        return dynamic_shape
