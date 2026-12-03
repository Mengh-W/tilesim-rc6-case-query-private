# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""DeepSeek V4 hc_pre_linear engineering model.

This wrapper exposes the fixed PyPTO-aligned single-kernel hc_pre_linear model
from the regular TileSim ops tree. It is intentionally not registered as
``OpType.HcPre`` because it models only the AIC linear subtask, not the full
hc_pre fused operator.
"""
from __future__ import annotations

from typing import Any

from core.common.entity import DType
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.hc_pre_linear.a2a3.dsl import hc_pre_linear


class EngHcPreLinear(EngineeringOperator):
    """Single logical-block PyPTO hc_pre_linear model for accuracy debugging."""

    operator_dsl = hc_pre_linear

    def _input_check(self):
        input_dict = self.op_input.input_dict or {}
        task_id = int(input_dict.get("task_id", 1))
        linear_ok = int(input_dict.get("linear_ok", 16))
        if task_id < 0 or task_id >= linear_ok:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: task_id must be in [0, {linear_ok}) "
                "for the single-row-block hc_pre_linear model"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_dict = self.op_input.input_dict or {}
        hc_mult = int(input_dict.get("hc_mult", 4))
        d = int(input_dict.get("d", 4096))
        hc_dim = int(input_dict.get("hc_dim", hc_mult * d))
        mix_hc = int(input_dict.get("mix_hc", (2 + hc_mult) * hc_mult))
        linear_ok = int(input_dict.get("linear_ok", 16))
        linear_k_per_split = int(input_dict.get("linear_k_per_split", hc_dim // linear_ok))

        dtype_hcfn = str(input_dict.get("dtype_hcfn", "FP32")).upper()

        return {
            "LINEAR_T_TILE": int(input_dict.get("linear_t_tile", 16)),
            "LINEAR_OK": linear_ok,
            "LINEAR_K_PER_SPLIT": linear_k_per_split,
            "LINEAR_K_CHUNK": int(input_dict.get("linear_k_chunk", 256)),
            "MIX_PAD": int(input_dict.get("mix_pad", 32)),
            "MIX_HC": mix_hc,
            "HC_DIM": hc_dim,
            "DTYPE_HCFN": DType.from_str(dtype_hcfn),
            "LINEAR_TASK_ID": int(input_dict.get("task_id", 1)),
        }
