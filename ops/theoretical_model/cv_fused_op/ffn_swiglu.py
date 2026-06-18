# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

SEQ, HIDDEN, INTER, dtype_x, dtype_w = T.define_symbol(5)


def ffn_swiglu(
    x: Tensor(shape=[SEQ, HIDDEN], dtype=dtype_x, mem_loc=MemLoc.GM),
    W_gate: Tensor(shape=[HIDDEN, INTER], dtype=dtype_w, mem_loc=MemLoc.GM),
    W_up: Tensor(shape=[HIDDEN, INTER], dtype=dtype_w, mem_loc=MemLoc.GM),
    W_down: Tensor(shape=[INTER, HIDDEN], dtype=dtype_w, mem_loc=MemLoc.GM),
    out: Tensor(shape=[SEQ, HIDDEN], dtype=dtype_x, mem_loc=MemLoc.L0C),
):
    """
    SwiGLU FFN DSL 实现
    公式: FFN(x) = (SiLU(x·W_gate) ⊙ (x·W_up)) · W_down
    """
    gate = Tensor(shape=[SEQ, INTER], dtype=dtype_x, mem_loc=MemLoc.L0C)
    up = Tensor(shape=[SEQ, INTER], dtype=dtype_x, mem_loc=MemLoc.L0C)
    sig = Tensor(shape=[SEQ, INTER], dtype=dtype_x, mem_loc=MemLoc.UB)
    _one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    gated = Tensor(shape=[SEQ, INTER], dtype=dtype_x, mem_loc=MemLoc.UB)

    T.TensorOp.gemm(gate, x, W_gate)
    T.TensorOp.gemm(up, x, W_up)

    T.TensorOp.muls(sig, gate, _one)
    T.TensorOp.exp(sig, sig)
    T.TensorOp.adds(sig, sig, _one)
    T.TensorOp.div(sig, _one, sig)

    T.TensorOp.mul(gated, gate, sig)
    T.TensorOp.mul(gated, gated, up)

    T.TensorOp.gemm(out, gated, W_down)
    T.TensorOp.store(out)


@op_registry.register([OpType.Swiglu, OpType.GroupedMatmulSwigluGMM], BackendType.THEO)
class TheoSwiGLUFFN(TheoreticalOperator):

    @property
    def operator_dsl(self):
        return ffn_swiglu

    def _input_check(self):
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            required_keys = ['seq', 'hidden_dim', 'intermediate_dim', 'input_dtype']
            missing = [key for key in required_keys if key not in input_dict]
            if missing:
                raise ValueError(f"[TheoOp.{self.__class__.__name__}]: inputs dict missing keys: {missing}")
            return
        s = self.op_input.input_shapes
        o = self.op_input.output_shapes
        if len(s) not in (3, 4):
            raise ValueError(f"[TheoOp.{self.__class__.__name__}]: inputs len must be 3 or 4")
        if len(o) != 1:
            raise ValueError(f"[TheoOp.{self.__class__.__name__}]: outputs len must be 1")
        if s[0][0] != o[0][0]:
            raise ValueError(f"[TheoOp.{self.__class__.__name__}]: SEQ mismatch")
        down_idx = 2 if len(s) == 3 else 3
        if s[down_idx][1] != o[0][1]:
            raise ValueError(f"[TheoOp.{self.__class__.__name__}]: HIDDEN mismatch")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = getattr(self.op_input, 'input_dict', None)
        if input_dict:
            return {
                'SEQ': input_dict['seq'],
                'HIDDEN': input_dict['hidden_dim'],
                'INTER': input_dict['intermediate_dim'],
                'dtype_x': DType.from_str(input_dict['input_dtype']),
                'dtype_w': DType.from_str(input_dict.get('weight_dtype', input_dict['input_dtype'])),
            }
        s = self.op_input.input_shapes
        inter = s[2][0] if len(s) == 3 else s[1][1]
        return {
            'SEQ': s[0][0],
            'HIDDEN': s[0][1],
            'INTER': inter,
            'dtype_x': self.op_input.input_dtypes[0],
            'dtype_w': self.op_input.input_dtypes[1],
        }
