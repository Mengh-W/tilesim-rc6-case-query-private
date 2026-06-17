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


@op_registry.register(OpType.Swiglu, BackendType.THEO)
class TheoSwiGLUFFN(TheoreticalOperator):
    operator_dsl = ffn_swiglu

    def _input_check(self):
        s = self.op_input.input_shapes
        o = self.op_input.output_shapes
        if len(s) != 4:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: inputs len must be 4 (x, W_gate, W_up, W_down)")
        if len(o) != 1:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: outputs len must be 1")
        if s[0][0] != o[0][0]:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: SEQ mismatch")
        if s[3][1] != o[0][1]:
            raise ValueError(f"[TheoOp.{TheoSwiGLUFFN.op_name}]: HIDDEN mismatch")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        s = self.op_input.input_shapes
        return {
            'SEQ': s[0][0],
            'HIDDEN': s[0][1],
            'INTER': s[1][1],
            'dtype_x': self.op_input.input_dtypes[0],
            'dtype_w': self.op_input.input_dtypes[1],
        }
