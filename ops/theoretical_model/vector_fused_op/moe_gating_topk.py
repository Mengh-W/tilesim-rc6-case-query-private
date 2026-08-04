# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator
from core.common import op_registry
from core.common import OpType, BackendType, DType, MemLoc
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor

ROW, COL, dtype = T.define_symbol(3)


def moe_gating_topk(
    x: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB),
):
    """
    MoEGatingTopK 理论极限 DSL 实现（近似）

    近似：Sigmoid + 额外算子叠加模拟 TopK 计算量
    """
    sig = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    _one = Tensor(shape=[1], dtype=DType.FP32, mem_loc=MemLoc.UB)
    tmp1 = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)
    tmp2 = Tensor(shape=[ROW, COL], dtype=dtype, mem_loc=MemLoc.UB)

    T.TensorOp.mul(sig, x, _one)
    T.TensorOp.exp(sig, sig)
    T.TensorOp.add(sig, sig, _one)
    T.TensorOp.div(sig, _one, sig)

    T.TensorOp.mul(tmp1, sig, sig)
    T.TensorOp.max(tmp2, tmp1, sig)
    T.TensorOp.min(tmp1, tmp2, sig)
    T.TensorOp.mul(out, tmp1, sig)
    T.TensorOp.store(out)


@op_registry.register(OpType.MoeGatingTopK, BackendType.THEO)
class TheoMoeGatingTopK(TheoreticalOperator):
    operator_dsl = moe_gating_topk

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[TheoOp.{TheoMoeGatingTopK.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        if len(input_shapes) != 2:
            raise ValueError(
                f"[TheoOp.{TheoMoeGatingTopK.op_name}]: inputs len must be 1"
            )
        if len(output_shapes) != 3:
            raise ValueError(
                f"[TheoOp.{TheoMoeGatingTopK.op_name}]: outputs len must be 1"
            )
        if input_shapes[0] != output_shapes[2]:
            raise ValueError(
                f"[TheoOp.{TheoMoeGatingTopK.op_name}]: input and output shape must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "ROW": int(input_dict["row"]),
                "COL": int(input_dict["col"]),
                "dtype": DType.from_str(input_dict["input_dtype"]),
            }

        input_shapes = self.op_input.input_shapes
        input_dtypes = self.op_input.input_dtypes
        return {
            "ROW": input_shapes[0][0],
            "COL": input_shapes[0][1],
            "dtype": input_dtypes[0],
        }
