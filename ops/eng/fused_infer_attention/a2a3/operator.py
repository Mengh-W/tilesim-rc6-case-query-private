# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
from typing import Any

from core.common import MemLoc, DType, OpType, BackendType
from core.common import op_registry
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.fused_infer_attention.a2a3.dsl import fused_infer_attention_l0



@op_registry.register(OpType.FusedInferAttentionScore, BackendType.ENG)
class EngFusedInferAttention(EngineeringOperator):
    operator_dsl = fused_infer_attention_l0


    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"s1", "s2", "d1", "d2", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngFusedInferAttention.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: inputs len must be 3"
            )
        if len(output_shapes) != 1:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: outputs len must be 1"
            )

        if input_shapes[0][0] != output_shapes[0][0]:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: S1 must be equal"
            )
        if input_shapes[1][1] != input_shapes[2][0]:
            raise ValueError(
                f"[EngOp.{EngFusedInferAttention.op_name}]: S2 must be equal"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict
        if input_dict:
            s1 = int(input_dict["s1"])
            s2 = int(input_dict["s2"])
            d1 = int(input_dict["d1"])
            d2 = int(input_dict["d2"])
            matmul_type = DType.from_str(input_dict["input_dtype"])
            vec_type = DType.from_str(
                input_dict.get("output_dtype", input_dict["input_dtype"])
            )
            b = int(input_dict.get("b", 1))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            b, s1, d1 = input_shapes[0]
            d1, s2 = input_shapes[1][-2:]
            d2 = input_shapes[2][1]

            matmul_type = input_dtypes[0]
            vec_type = DType.FP32

        s1_total = s1 * b
        t_s1c = int(input_dict.get("t_s1c", 32)) if input_dict else min(32, s1_total)
        t_s1v = int(input_dict.get("t_s1v", 32)) if input_dict else min(32, s1_total)
        t_s2c = int(input_dict.get("t_s2c", 64)) if input_dict else min(64, s2)
        t_s2v = int(input_dict.get("t_s2v", 64)) if input_dict else min(64, s2)
        n_s2 = int(input_dict.get("n_s2", 1)) if input_dict else 1
        return {
            "S1": s1_total,
            "S2": s2,
            "D1": d1,
            "D2": d2,
            "C_TYPE": matmul_type,
            "V_TYPE": vec_type,
            "t_s1c": t_s1c,
            "t_s1v": t_s1v,
            "t_s2c": t_s2c,
            "t_s2v": t_s2v,
            "n_s2": n_s2,
            "t_s2_trans": n_s2 * t_s1c,
        }
