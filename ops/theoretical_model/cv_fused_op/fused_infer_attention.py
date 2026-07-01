# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import OpType, BackendType, MemLoc, DType
from core.common import op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

S1, S2, D1, D2, dtype = T.define_symbol(5)


def fused_infer_attention(
    q: Tensor(shape=[S1, D1], dtype=dtype, mem_loc=MemLoc.GM),
    k: Tensor(shape=[D1, S2], dtype=dtype, mem_loc=MemLoc.GM),
    v: Tensor(shape=[S2, D2], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.GM),
):
    """FusedInferAttention 理论极限 DSL 实现（近似）"""
    qk_l0c = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.L0C)
    qk_ub = Tensor(shape=[S1, S2], dtype=dtype, mem_loc=MemLoc.UB)
    reduce_result = Tensor(shape=[S1, 1], dtype=dtype, mem_loc=MemLoc.UB)
    out_l0c = Tensor(shape=[S1, D2], dtype=dtype, mem_loc=MemLoc.L0C)

    T.TensorOp.gemm(qk_l0c, q, k)
    T.TensorOp.mul(qk_ub, qk_l0c, qk_l0c)
    T.TensorOp.reduce_max(reduce_result, qk_ub)
    T.TensorOp.broadcast(qk_ub, reduce_result)
    T.TensorOp.sub(qk_ub, qk_ub, qk_ub)
    T.TensorOp.exp(qk_ub, qk_ub)
    T.TensorOp.reduce_sum(reduce_result, qk_ub)
    T.TensorOp.broadcast(qk_ub, reduce_result)
    T.TensorOp.div(qk_ub, qk_ub, qk_ub)
    T.TensorOp.gemm(out_l0c, qk_ub, v)
    T.TensorOp.store(out_l0c)


@op_registry.register(OpType.FusedInferAttentionScore, BackendType.THEO)
class TheoFusedInferAttention(TheoreticalOperator):
    operator_dsl = fused_infer_attention

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"b", "n1", "s1", "s2", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoFusedInferAttention.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 4:
            raise ValueError(
                f"[TheoOp.{TheoFusedInferAttention.op_name}]: inputs len must be 4"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[TheoOp.{TheoFusedInferAttention.op_name}]: outputs len must be 1"
            )

        if input_shapes[0][0] != output_shapes[0][0]:
            raise ValueError(
                f"[TheoOp.{TheoFusedInferAttention.op_name}]: S1 must be equal"
            )
        if input_shapes[1][1] != input_shapes[2][0]:
            raise ValueError(
                f"[TheoOp.{TheoFusedInferAttention.op_name}]: S2 must be equal"
            )
        if input_shapes[0][1] != input_shapes[1][0]:
            raise ValueError(
                f"[TheoOp.{TheoFusedInferAttention.op_name}]: D1 must be equal"
            )
        if input_shapes[2][1] != output_shapes[0][1]:
            raise ValueError(
                f"[TheoOp.{TheoFusedInferAttention.op_name}]: D2 must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            b = int(input_dict["b"])
            n1 = int(input_dict["n1"])
            s1 = int(input_dict["s1"])
            s2 = int(input_dict["s2"])
            d1 = int(input_dict["d1"])
            d2 = int(input_dict["d2"])
            c_type = DType.from_str(input_dict["input_dtype"])
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            if len(input_shapes[0]) == 4:
                b, s1, n1, d1 = input_shapes[0]
            elif len(input_shapes[0]) == 2:
                s1, d1 = input_shapes[0]
                b, n1 = 1, 1
            else:
                raise ValueError(
                    f"[TheoOp.{TheoFusedInferAttention.op_name}]: input shape must be 2 or 4"
                )
            _, s2, _, _ = input_shapes[1]
            d2 = input_shapes[2][-1]
            c_type = input_dtypes[0]

        return {
            "S1": s1 * b * n1,
            "S2": s2,
            "D1": d1,
            "D2": d2,
            "dtype": c_type,
        }
