# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc

from .dsl import softmax

@op_registry.register(OpType.Softmax, BackendType.THEO)
class TheoSoftmax(TheoreticalOperator):
    operator_dsl = softmax

    def _input_check(self):
        if len(self.op_input.input_shapes) != 1:
            raise ValueError(f'input num is {len(self.op_input.input_shapes)}, but softmax need 1 input')
        if len(self.op_input.input_shapes[0]) != 2:
            raise ValueError(f'input dim is {len(self.op_input.input_shapes[0])}, but softmax need 2-dim input')

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        dynamic_shape = {
            'M': self.op_input.input_shapes[0][0],
            'N': self.op_input.input_shapes[0][1],
            'dtype': self.op_input.input_dtypes[0],
            'mem_loc': MemLoc.GM,
        }
        return dynamic_shape
