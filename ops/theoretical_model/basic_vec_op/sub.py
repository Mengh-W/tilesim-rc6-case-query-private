# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.common import OpType, BackendType, DType, MemLoc
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype = T.define_symbol(3)


def tile_sub(
    src1: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    src2: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    T.TensorOp.sub(out, src1, src2)
    T.TensorOp.store(out)


@op_registry.register(OpType.Sub, BackendType.THEO)
class TheoSub(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return tile_sub

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['input_dtype', 'row', 'col', 'total_elements']
            missing = [key for key in required_keys if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.sub]: inputs dict missing keys: {missing}")
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) == 1:
            input_shapes.append(input_shapes[0])
        if len(input_shapes) > 2:
            raise ValueError("[TheoOp.sub]: inputs len must be <= 2")
        if len(output_shapes) != 1:
            raise ValueError("[TheoOp.sub]: outputs len must be 1")
        if len(input_shapes[0]) != 2:
            raise ValueError("[TheoOp.sub]: inputs must be 2D")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            return {
                'ROW': input_dict['row'],
                'COL': input_dict['col'],
                'dtype': DType.from_str(input_dict['input_dtype']),
            }
        return {
            'ROW': self.op_input.input_shapes[0][0],
            'COL': self.op_input.input_shapes[0][1],
            'dtype': self.op_input.input_dtypes[0],
        }
