# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""AddRMSNorm A5/Arch35 engineering model.

This operator mirrors the Ascend C Arch35 RegBase kernel structure:
  - Tiling replay (NORMAL vs SPLIT_D) selects the DSL variant at runtime.
  - VF segments (CalculateXAdd, CalculateY, ComputeFormer, ComputeLatter)
    use ``with T.vf(...)`` / ``T.vinst.*``.
  - Guarded FP16 NORMAL and SPLIT_D specializations preserve compiled VF
    boundaries and explicit predicate, reduction, Rstd and Cast instructions.
    Other dtype/tiling combinations retain the existing DSL paths.

See ``docs/dsl_ir_redesign/ADDRMSNORM_A5_ARCH35_MODELING_PLAN.md`` §4.3 for
the variant-selection design.
"""
from __future__ import annotations

import math
from typing import Any

from core.common.entity import DType, MemLoc, OpType, BackendType
from core.common.op_registry import op_registry
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.arch import ArchName, BuiltinHardwareTarget, load_arc_config
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.add_rms_norm.a5.dsl import (
    addrmsnorm_a5_normal_b16,
    addrmsnorm_a5_normal_fp32,
    addrmsnorm_a5_split_d_b16,
    addrmsnorm_a5_split_d_fp32,
    addrmsnorm_normal_fp16,
    addrmsnorm_split_d_fp16_12288,
    addrmsnorm_split_d_fp16_wide,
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
            if dtype_x == DType.FP16 and dtype_gamma == DType.FP16 and col in (4096, 8192):
                self._selected_dsl = addrmsnorm_normal_fp16
        else:
            self._selected_dsl = addrmsnorm_a5_split_d_b16 if is_b16 else addrmsnorm_a5_split_d_fp32
            if (dtype_x == DType.FP16 and dtype_gamma == DType.FP16
                    and col == 12288 and tiling.ubFactor == 8192
                    and tiling.ubLoop == 1 and tiling.colBuferLength == 8192):
                self._selected_dsl = addrmsnorm_split_d_fp16_12288
            if (dtype_x == DType.FP16 and dtype_gamma == DType.FP16
                    and col in (32768, 33024) and tiling.ubFactor == 8192
                    and tiling.ubLoop == 4 and tiling.colBuferLength == 8192):
                self._selected_dsl = addrmsnorm_split_d_fp16_wide

        if self._selected_dsl is addrmsnorm_a5_split_d_b16:
            # The generic split path explicitly models source DataCopyPad.
            self.costmodel_selection = CostModelSelection(
                suite=CostModelSuite.ASCEND_C_API,
                fallback_suite=CostModelSuite.ASCEND_C_API,
            )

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
            "EPSILON": epsilon,
            "FOLD_POINT": tiling.binAddQuotient,
            "DTYPE_KIND": {DType.FP32: 0, DType.FP16: 1, DType.BF16: 2}[dtype_x],
            "GAMMA_KIND": {DType.FP32: 0, DType.FP16: 1, DType.BF16: 2}[dtype_gamma],
        }
        if tiling.mode == "SPLIT_D":
            dynamic_shape["UB_FACTOR"] = tiling.ubFactor
            dynamic_shape["UB_LOOP"] = tiling.ubLoop
            dynamic_shape["COL_BUFER_LENGTH"] = tiling.colBuferLength
            tail_columns = col - tiling.ubLoop * tiling.ubFactor
            full_tail_pairs, tail = divmod(tail_columns, tiling.ubFactor)
            pairs = full_tail_pairs + int(tail > 0)
            first = tiling.ubFactor // 2 + tail if 0 < tail <= tiling.ubFactor // 2 else tiling.ubFactor
            second = tiling.ubFactor // 2 if 0 < tail <= tiling.ubFactor // 2 else (tail or tiling.ubFactor)
            dynamic_shape.update(
                X_BYTES=int(dtype_x.size), GAMMA_BYTES=int(dtype_gamma.size), TAIL_PAIRS=full_tail_pairs,
                PAIR_CALLS=2 * pairs, FORMER_CALLS=tiling.ubLoop + pairs,
                FIRST_COUNT=first, SECOND_COUNT=second,
                FIRST_POWER=tiling.ubFactor // 2 if 0 < tail <= tiling.ubFactor // 2 else tiling.ubFactor,
                SECOND_POWER=tiling.ubFactor // 2 if tail else tiling.ubFactor,
            )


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
