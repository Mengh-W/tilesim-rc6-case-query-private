# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common.entity import DType
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

B, D_IN, D_OUT, L, K, dtype = T.define_symbol(6)


def causal_conv1d(
    x: Tensor(shape=[B, D_IN, L], dtype=dtype, mem_loc=MemLoc.GM),
    weight: Tensor(shape=[D_OUT, D_IN, K], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[B, D_OUT, L], dtype=dtype, mem_loc=MemLoc.L0C),
):
    """
    CausalConv1D 理论极限 DSL 实现（近似）

    近似为矩阵乘：
    [B*L, D_IN*K] @ [D_IN*K, D_OUT] -> [B*L, D_OUT]
    """
    x_flat = Tensor(shape=[B * L, D_IN * K], dtype=dtype, mem_loc=MemLoc.GM)
    w_flat = Tensor(shape=[D_IN * K, D_OUT], dtype=dtype, mem_loc=MemLoc.GM)

    T.TensorOp.gemm(out, x_flat, w_flat)
    T.TensorOp.store(out)


@op_registry.register(OpType.Conv2D, BackendType.THEO)
class TheoCausalConv1d(TheoreticalOperator):
    operator_dsl = causal_conv1d

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"b", "d_in", "d_out", "l", "k", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoCausalConv1d.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 2:
            raise ValueError(
                f"[TheoOp.{TheoCausalConv1d.op_name}]: inputs len must be 2"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[TheoOp.{TheoCausalConv1d.op_name}]: outputs len must be 1"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "B": int(input_dict["b"]),
                "D_IN": int(input_dict["d_in"]),
                "D_OUT": int(input_dict["d_out"]),
                "L": int(input_dict["l"]),
                "K": int(input_dict["k"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        b, d_in, l = input_shapes[0]
        d_out, d_in_w, k = input_shapes[1]
        return {
            "B": b,
            "D_IN": d_in,
            "D_OUT": d_out,
            "L": l,
            "K": k,
            "dtype": input_dtypes[0],
        }
