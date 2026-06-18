# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from ops.theoretical_model.vector_fused_op.reduce_max import ReduceExtraParam


d1, d2 = 128, 128
d_type = DType.FP32


def theo_argmax(
    src: Tensor(shape=[d1, d2], dtype=d_type, mem_loc=MemLoc.GM),
    out: Tensor(shape=[d1, 1], dtype=DType.INT64, mem_loc=MemLoc.UB),
):
    T.TensorOp.reduce_max(out, src, config={"reduce_axis": 1})
    T.TensorOp.store(out)


@op_registry.register(OpType.Argmax, BackendType.THEO)
class TheoArgmax(TheoreticalOperator):
    operator_dsl = theo_argmax
    extra_param_class = ReduceExtraParam

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['row', 'col', 'input_dtype']
            missing = [key for key in required_keys if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.__class__.__name__}]: inputs dict missing keys: {missing}")
            return
        shapes = self.op_input.input_shapes
        if len(shapes) != 1:
            raise ValueError(f"[TheoOp.{self.__class__.__name__}]: inputs len must be 1")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            rows_val = input_dict['row']
            cols_val = input_dict['col']
            dtype_val = DType.from_str(input_dict['input_dtype'])

            param: ReduceExtraParam = self.op_input.param
            if param.reduce_axis is None or len(param.reduce_axis) == 0:
                reduce_axis = [-1]
            else:
                reduce_axis = param.reduce_axis

            is_reduced = [False, False]
            for i in reduce_axis:
                is_reduced[i] = True
            a_axis, r_axis = 1, 1
            for i in range(2):
                if is_reduced[i]:
                    r_axis *= [rows_val, cols_val][i]
                else:
                    a_axis *= [rows_val, cols_val][i]

            return {
                "d1": a_axis,
                "d2": r_axis,
                "d_type": dtype_val,
            }

        a_axis = 1
        r_axis = 1
        has_r_axis = False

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

        a_axis //= r_axis

        if not has_r_axis:
            raise ValueError(f"[TheoOp.{self.__class__.__name__}]: reduce_axis must have at least one element")

        return {
            "d1": int(a_axis),
            "d2": r_axis,
            "d_type": self.op_input.input_dtypes[0],
        }
