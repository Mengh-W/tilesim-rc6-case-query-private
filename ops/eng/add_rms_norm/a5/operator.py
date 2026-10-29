# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""AddRMSNorm A5/Arch35 engineering model.

This operator mirrors the Ascend C Arch35 RegBase kernel structure:
  - Tiling replay (NORMAL vs SPLIT_D) selects the DSL variant at runtime.
  - VF segments (CalculateXAdd, CalculateY, ComputeFormer, ComputeLatter)
    use ``with T.vf(...)`` / ``T.vinst.*``.
  - Reduce/Rstd use ``T.compute.*`` (VInst lacks ReduceSum/Sqrt).

See ``docs/dsl_ir_redesign/ADDRMSNORM_A5_ARCH35_MODELING_PLAN.md`` §4.3 for
the variant-selection design.
"""
from __future__ import annotations

import math
from typing import Any

from core.common.entity import DType, MemLoc, OpType, BackendType
from core.common.op_registry import op_registry
from core.arch import ArchName, BuiltinHardwareTarget, load_arc_config
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.add_rms_norm.a5.dsl import (
    addrmsnorm_a5_normal_b16,
    addrmsnorm_a5_normal_fp32,
    addrmsnorm_a5_split_d_b16,
    addrmsnorm_a5_split_d_fp32,
)
from ops.eng.add_rms_norm.a5.tiling import (
    AddRmsNormA5Tiling,
    replay_arch35_tiling,
)

# Default epsilon for rstd (source: aclnnAddRmsNorm default).
_DEFAULT_EPSILON = 1e-6


@op_registry.register(OpType.AddRmsNorm, BackendType.ENG)
class EngAddRmsNormA5(EngineeringOperator):
    """AddRMSNorm A5/Arch35 engineering model with VF segments.

    Inputs:  x1, x2, gamma
    Outputs: y, rstd, x_out

    The DSL variant (NORMAL/SPLIT_D × b16/fp32) is selected at runtime by
    replaying the Arch35 tiling logic. The selected DSL function is exposed
    via the ``operator_dsl`` property, which is read by
    ``EngineeringOperator.run()`` after ``_dynamic_shape_assign`` has stored
    the selection on ``self._selected_dsl``.
    """

    def _input_check(self):
        if self.op_input.input_dict:
            required_keys = {"row", "col", "input_dtype"}
            for key in required_keys:
                if key not in self.op_input.input_dict:
                    raise ValueError(
                        f"[EngOp.{EngAddRmsNormA5.op_name}]: missing required input_dict key '{key}'"
                    )
            return

        input_shapes = self.op_input.input_shapes
        output_shapes = self.op_input.output_shapes

        if len(input_shapes) != 3:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormA5.op_name}]: inputs len must be 3 (x1, x2, gamma)"
            )
        if len(output_shapes) != 3:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormA5.op_name}]: outputs len must be 3 (y, rstd, x_out)"
            )

        if input_shapes[0][:-1] != input_shapes[1][:-1] or input_shapes[0][-1] != input_shapes[1][-1]:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormA5.op_name}]: x1 {input_shapes[0]} and x2 {input_shapes[1]} must have the same shape"
            )
        col = input_shapes[0][-1]
        if input_shapes[2][0] != col:
            raise ValueError(
                f"[EngOp.{EngAddRmsNormA5.op_name}]: gamma shape {input_shapes[2]} incompatible with col={col}"
            )

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        # ── Extract row / col / dtype ────────────────────────────────────
        input_dict = self.op_input.input_dict
        if input_dict:
            row = int(input_dict["row"])
            col = int(input_dict["col"])
            dtype_x = DType.from_str(input_dict["input_dtype"])
            dtype_gamma = DType.from_str(input_dict.get("gamma_dtype", input_dict["input_dtype"]))
            epsilon = float(input_dict.get("epsilon", _DEFAULT_EPSILON))
        else:
            input_shapes = self.op_input.input_shapes
            input_dtypes = self.op_input.input_dtypes
            row = math.prod(input_shapes[0][:-1])
            col = input_shapes[0][-1]
            dtype_x = input_dtypes[0]
            dtype_gamma = input_dtypes[2]
            epsilon = _DEFAULT_EPSILON

        dtype_rstd = DType.FP32

        # ── Load platform config for tiling replay ───────────────────────
        arc_config = load_arc_config(self.op_input.target)
        total_ub_size = int(arc_config.local_mem[MemLoc.UB])
        total_core_num = (
            self.op_input.aiv_core_num
            or arc_config.core_config.vec_core_num
        )

        # ── Replay Arch35 tiling ─────────────────────────────────────────
        dtype_str = dtype_x.name if hasattr(dtype_x, "name") else str(dtype_x)
        tiling = replay_arch35_tiling(
            num_row=row,
            num_col=col,
            dtype_str=dtype_str,
            epsilon=epsilon,
            total_core_num=total_core_num,
            total_ub_size=total_ub_size,
        )

        # ── Select DSL variant ───────────────────────────────────────────
        is_b16 = dtype_str in ("FP16", "BF16")
        if tiling.mode == "NORMAL":
            self._selected_dsl = addrmsnorm_a5_normal_b16 if is_b16 else addrmsnorm_a5_normal_fp32
        else:
            self._selected_dsl = addrmsnorm_a5_split_d_b16 if is_b16 else addrmsnorm_a5_split_d_fp32

        # ── Build dynamic_shape dict ─────────────────────────────────────
        dynamic_shape: dict[str, Any] = {
            "ROW": row,
            "COL": col,
            "NUM_CORES": tiling.useCoreNum,
            "BLOCK_FACTOR": tiling.blockFactor,
            "NUM_COL_ALIGN": tiling.numColAlign,
            "ROW_FACTOR": tiling.rowFactor,
            "dtype_x": dtype_x,
            "dtype_gamma": dtype_gamma,
            "dtype_rstd": dtype_rstd,
        }
        if tiling.mode == "SPLIT_D":
            dynamic_shape["UB_FACTOR"] = tiling.ubFactor
            dynamic_shape["UB_LOOP"] = tiling.ubLoop
            dynamic_shape["COL_BUFER_LENGTH"] = tiling.colBuferLength

        # Stash tiling result for debugging / trace annotation.
        self._tiling_result = tiling
        return dynamic_shape

    @property
    def operator_dsl(self):
        """Return the DSL variant selected by ``_dynamic_shape_assign``."""
        return getattr(self, "_selected_dsl", None)


if __name__ == "__main__":
    input_shapes = [[1, 20, 1024, 128], [1, 20, 1024, 128], [128]]
    output_shapes = [[1, 20, 1024, 128], [1, 20, 1024, 1], [1, 20, 1024, 128]]
    input_dtypes = ["FP16", "FP16", "FP16"]
    output_dtypes = ["FP16", "FP32", "FP16"]

    op_input = {
        "input_shapes": input_shapes,
        "output_shapes": output_shapes,
        "input_dtypes": input_dtypes,
        "output_dtypes": output_dtypes,
        "target": BuiltinHardwareTarget(ArchName.N910B3, aiv_core_num=48),
    }

    op_input_obj = EngAddRmsNormA5.op_input_convert(op_input)
    res = EngAddRmsNormA5(op_input_obj).run()
    res.print_format()
