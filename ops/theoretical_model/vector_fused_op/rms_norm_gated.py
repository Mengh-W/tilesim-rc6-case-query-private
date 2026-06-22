# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype_x, dtype_gamma, dtype_y = T.define_symbol(5)


def rms_norm_gated(
    x: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    weight: Tensor(shape=[COL], dtype=dtype_gamma, mem_loc=MemLoc.GM),
    gate: Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype_y, mem_loc=MemLoc.UB),
):
    sq = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    reduce = Tensor(shape=[ROW, 1], dtype=dtype_x, mem_loc=MemLoc.UB)
    sig = Tensor(shape=[ROW, COL], dtype=dtype_x, mem_loc=MemLoc.UB)
    _one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)

    # RMSNorm: x → normed
    T.TensorOp.mul(sq, x, x)
    T.TensorOp.reduce_sum(reduce, sq, config={'reduce_axis': -1})
    T.TensorOp.muls(reduce, reduce, _one)
    T.TensorOp.adds(reduce, reduce, _one)
    T.TensorOp.sqrt(reduce, reduce)
    T.TensorOp.div(reduce, _one, reduce)
    T.TensorOp.broadcast(sq, reduce)
    T.TensorOp.mul(sq, sq, x)
    T.TensorOp.mul(sq, sq, weight)

    # SiLU(gate) = gate * sigmoid(gate)
    T.TensorOp.muls(sig, gate, _one)
    T.TensorOp.exp(sig, sig)
    T.TensorOp.adds(sig, sig, _one)
    T.TensorOp.div(sig, _one, sig)
    T.TensorOp.mul(sig, gate, sig)

    # rmsnorm(x) * silu(gate)
    T.TensorOp.mul(out, sq, sig)
    T.TensorOp.store(out)


@op_registry.register(OpType.RmsNormGated, BackendType.THEO)
class TheoRmsNormGated(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return rms_norm_gated

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['row', 'col', 'input_dtype']
            missing = [key for key in required_keys if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: inputs dict missing keys: {missing}")
            return
        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 3:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: inputs len must be 3")
        if len(output_shapes) != 1:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: outputs len must be 1")
        if len(input_shapes[0]) != 2:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: inputs must be 2D")
        if input_shapes[1] != [input_shapes[0][-1]]:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: weight shape must match hidden dim")
        if input_shapes[2] != input_shapes[0]:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: gate shape must match x shape")
        if output_shapes[0] != input_shapes[0]:
            raise ValueError(f"[TheoOp.{TheoRmsNormGated.op_name}]: output shape must match x shape")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            return {
                'ROW': input_dict['row'],
                'COL': input_dict['col'],
                'dtype_x': DType.from_str(input_dict['input_dtype']),
                'dtype_gamma': DType.from_str(input_dict.get('gamma_dtype', input_dict['input_dtype'])),
                'dtype_y': DType.from_str(input_dict.get('output_dtype', input_dict['input_dtype'])),
            }
        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes
        return {
            'ROW': input_shapes[0][0],
            'COL': input_shapes[0][1],
            'dtype_x': input_dtypes[0],
            'dtype_gamma': input_dtypes[1],
            'dtype_y': output_dtypes[0],
        }
