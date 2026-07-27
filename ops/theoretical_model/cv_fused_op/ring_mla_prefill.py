# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Theoretical lower bound for RINGMLAPrefillBF16Kernel."""

from typing import Any

from core.common import BackendType, MemLoc, OpType, op_registry
from core.common.entity import DType
from core.frontend.dsl.grammar.kernel import T
from core.frontend.dsl.grammar.tensor import Tensor
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

TOKENS, HEADS, MAIN_D, ROPE_D, VALUE_D, dtype = T.define_symbol(6)
ERR_PREFIX = "[TheoOp.RINGMLAPrefill]"


def ring_mla_prefill(
    q_main: Tensor(shape=[TOKENS, MAIN_D], dtype=dtype, mem_loc=MemLoc.GM),
    q_rope: Tensor(shape=[TOKENS, ROPE_D], dtype=dtype, mem_loc=MemLoc.GM),
    k_main: Tensor(shape=[MAIN_D, TOKENS], dtype=dtype, mem_loc=MemLoc.GM),
    k_rope: Tensor(shape=[ROPE_D, TOKENS], dtype=dtype, mem_loc=MemLoc.GM),
    value: Tensor(shape=[TOKENS, VALUE_D], dtype=dtype, mem_loc=MemLoc.GM),
    out: Tensor(shape=[TOKENS, VALUE_D], dtype=dtype, mem_loc=MemLoc.GM),
):
    """Run main and RoPE QK paths for each head, then apply PV attention."""
    qk_main_l0c = Tensor(shape=[TOKENS, TOKENS], dtype=dtype, mem_loc=MemLoc.L0C)
    qk_rope_l0c = Tensor(shape=[TOKENS, TOKENS], dtype=dtype, mem_loc=MemLoc.L0C)
    scores = Tensor(shape=[TOKENS, TOKENS], dtype=dtype, mem_loc=MemLoc.UB)
    row_max = Tensor(shape=[TOKENS, 1], dtype=dtype, mem_loc=MemLoc.UB)
    out_l0c = Tensor(shape=[TOKENS, VALUE_D], dtype=dtype, mem_loc=MemLoc.L0C)

    for _ in range(HEADS):
        T.TensorOp.gemm(qk_main_l0c, q_main, k_main, config={})
        T.TensorOp.gemm(qk_rope_l0c, q_rope, k_rope, config={})
        T.TensorOp.add(scores, qk_main_l0c, qk_rope_l0c)
        T.TensorOp.reduce_max(row_max, scores, config={"reduce_axis": 1})
        T.TensorOp.broadcast(scores, row_max)
        T.TensorOp.sub(scores, scores, scores)
        T.TensorOp.exp(scores, scores)
        T.TensorOp.reduce_sum(row_max, scores, config={"reduce_axis": 1})
        T.TensorOp.broadcast(scores, row_max)
        T.TensorOp.div(scores, scores, scores)
        T.TensorOp.gemm(out_l0c, scores, value, config={})
        T.TensorOp.store(out_l0c)


@op_registry.register(OpType.RINGMLAPrefillBF16Kernel, BackendType.THEO)
class TheoRingMlaPrefill(TheoreticalOperator):
    operator_dsl = ring_mla_prefill

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {
                "tokens",
                "heads",
                "main_d",
                "rope_d",
                "value_d",
                "input_dtype",
            }
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"{ERR_PREFIX}: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes
        input_dtypes = self.op_input.input_dtypes
        output_dtypes = self.op_input.output_dtypes

        if len(input_shapes) != 15 or len(output_shapes) != 1:
            raise ValueError(f"{ERR_PREFIX}: requires 15 inputs and 1 output")
        if len(input_dtypes) != 15 or len(output_dtypes) != 1:
            raise ValueError(f"{ERR_PREFIX}: dtype count mismatch")
        if (
            any(len(shape) != 3 for shape in input_shapes[:5])
            or len(output_shapes[0]) != 3
        ):
            raise ValueError(f"{ERR_PREFIX}: first 5 inputs and output must be 3D")
        if input_shapes[0] != output_shapes[0]:
            raise ValueError(f"{ERR_PREFIX}: Q main and output shapes must match")
        if any(shape[:2] != input_shapes[0][:2] for shape in input_shapes[1:5]):
            raise ValueError(
                f"{ERR_PREFIX}: Q/K/V token and head dimensions must match"
            )
        if any(input_dtypes[index] != input_dtypes[0] for index in range(1, 5)):
            raise ValueError(f"{ERR_PREFIX}: Q/K/V dtypes must match")
        if output_dtypes[0] != input_dtypes[0]:
            raise ValueError(f"{ERR_PREFIX}: output dtype must match Q main")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            return {
                "TOKENS": int(input_dict["tokens"]),
                "HEADS": int(input_dict["heads"]),
                "MAIN_D": int(input_dict["main_d"]),
                "ROPE_D": int(input_dict["rope_d"]),
                "VALUE_D": int(input_dict["value_d"]),
                "dtype": DType.from_str(input_dict["input_dtype"])
            }

        q_main, q_rope, _, _, value = self.op_input.input_shapes[:5]
        return {
            "TOKENS": q_main[0],
            "HEADS": q_main[1],
            "MAIN_D": q_main[2],
            "ROPE_D": q_rope[2],
            "VALUE_D": value[2],
            "dtype": self.op_input.input_dtypes[0],
        }
