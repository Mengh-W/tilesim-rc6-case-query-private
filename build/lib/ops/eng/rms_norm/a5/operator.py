# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5/Arch35 RmsNorm engineering model."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.backend.planning.mappings import LinearIndexMapping
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import DType, MemLoc
from core.arch.loader import load_arc_config
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.rms_norm.a5.dsl import (
    rms_norm_normal_bf16,
    rms_norm_normal_fp16,
    rms_norm_normal_fp32,
    rms_norm_split_bf16,
    rms_norm_split_fp16,
    rms_norm_split_fp32,
    rmsnorm_normal_bf16_fp32_gamma,
    rmsnorm_split_d_bf16_fp32_gamma,
)
from ops.eng.rms_norm.a5.tiling import (
    replay_rms_norm_a5_tiling,
)


_DEFAULT_EPSILON = 1e-6
_SUPPORTED_A5_DTYPE_PAIRS = {
    (DType.FP16, DType.FP16),
    (DType.FP16, DType.FP32),
    (DType.BF16, DType.BF16),
    (DType.BF16, DType.FP32),
    (DType.FP32, DType.FP32),
}
_VFSIM_OUT_DIR = str(Path(__file__).resolve().parents[4] / "output" / "vfsimulator" / "rms_norm")


@dataclass
class RmsNormExtraParam(StrictOperatorExtraParam):
    epsilon: float = _DEFAULT_EPSILON
    axis: int | None = None
    normalized_shape: list[int] | None = None


class EngRmsNormA5(EngineeringOperator):
    """Source-faithful A5 RmsNorm model for the public two-input contract."""

    extra_param_class = RmsNormExtraParam
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.ASCEND_C_API,
    )

    @property
    def core_mapping(self):
        return LinearIndexMapping(index_order=("core_id",))

    def _load_arc_config(self):
        return load_arc_config(self.op_input.target)

    def _effective_aiv_core_num(self, arc_config=None) -> int:
        arc_config = arc_config or self._load_arc_config()
        return int(self.op_input.aiv_core_num or arc_config.core_config.vec_core_num)

    @staticmethod
    def _infer_rstd_shape(x_shape: list[int], gamma_rank: int) -> list[int]:
        return list(x_shape[:-gamma_rank]) + [1] * gamma_rank

    def _parse_case(
        self,
    ) -> tuple[list[int], list[int], list[int], list[int], DType, DType, DType, DType, float]:
        input_dict = self.op_input.input_dict
        if input_dict:
            if "shapes" in input_dict:
                shapes = input_dict["shapes"]
                if len(shapes) != 2:
                    raise ValueError(f"[EngOp.{self.op_name()}]: shapes must contain x and gamma")
                x_shape = [int(value) for value in shapes[0]]
                raw_gamma_shape = shapes[1]
            elif "input_shape" in input_dict:
                x_shape = [int(value) for value in input_dict["input_shape"]]
                raw_gamma_shape = input_dict.get("gamma_shape")
            elif {"row", "col"} <= set(input_dict):
                x_shape = [int(input_dict["row"]), int(input_dict["col"])]
                raw_gamma_shape = input_dict.get("gamma_shape")
            else:
                raise ValueError(
                    f"[EngOp.{self.op_name()}]: A5 input_dict requires shapes, input_shape, or row/col"
                )
            gamma_shape = (
                [int(value) for value in raw_gamma_shape]
                if raw_gamma_shape is not None
                else ([x_shape[-1]] if x_shape else [])
            )
            input_dtype = str(input_dict.get("input_dtype", "BF16")).upper()
            x_dtype = DType.from_str(input_dtype)
            gamma_dtype = DType.from_str(
                str(input_dict.get("gamma_dtype", "FP32")).upper()
            )
            y_dtype = DType.from_str(
                str(input_dict.get("output_dtype", input_dtype)).upper()
            )
            rstd_dtype = DType.from_str(str(input_dict.get("rstd_dtype", "FP32")).upper())
            inferred_rstd = self._infer_rstd_shape(x_shape, len(gamma_shape))
            y_shape = [int(value) for value in input_dict.get("output_shape", x_shape)]
            rstd_shape = [int(value) for value in input_dict.get("rstd_shape", inferred_rstd)]
            epsilon = input_dict.get("epsilon", getattr(self.op_input.param, "epsilon", _DEFAULT_EPSILON))
            return (
                x_shape,
                gamma_shape,
                y_shape,
                rstd_shape,
                x_dtype,
                gamma_dtype,
                y_dtype,
                rstd_dtype,
                epsilon,
            )

        if len(self.op_input.input_shapes or []) != 2:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 inputs len must be 2 (x, gamma)")
        if len(self.op_input.output_shapes or []) != 2:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 outputs len must be 2 (y, rstd)")
        if len(self.op_input.input_dtypes or []) != 2:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 input dtypes len must be 2")
        if len(self.op_input.output_dtypes or []) != 2:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 output dtypes len must be 2")
        return (
            [int(value) for value in self.op_input.input_shapes[0]],
            [int(value) for value in self.op_input.input_shapes[1]],
            [int(value) for value in self.op_input.output_shapes[0]],
            [int(value) for value in self.op_input.output_shapes[1]],
            self.op_input.input_dtypes[0],
            self.op_input.input_dtypes[1],
            self.op_input.output_dtypes[0],
            self.op_input.output_dtypes[1],
            getattr(self.op_input.param, "epsilon", _DEFAULT_EPSILON),
        )

    def _input_check(self) -> None:
        (
            x_shape,
            gamma_shape,
            y_shape,
            rstd_shape,
            x_dtype,
            gamma_dtype,
            y_dtype,
            rstd_dtype,
            epsilon,
        ) = self._parse_case()
        self._check_last_axis(len(x_shape))
        self._check_normalized_shape(gamma_shape)
        if getattr(self.op_input.param, 'axis', None) is not None and len(gamma_shape) != 1:
            raise ValueError('Explicit last-axis normalization requires rank-1 gamma')
        if type(epsilon) not in (int, float):
            raise ValueError('epsilon must be numeric')
        arc_config = self._load_arc_config()
        if not 1 <= len(x_shape) <= 8:
            raise ValueError(f"[EngOp.{self.op_name()}]: x rank must be in [1, 8]")
        if not 1 <= len(gamma_shape) <= 8:
            raise ValueError(f"[EngOp.{self.op_name()}]: gamma rank must be in [1, 8]")
        if len(gamma_shape) > len(x_shape):
            raise ValueError(f"[EngOp.{self.op_name()}]: gamma rank cannot exceed x rank")
        if any(value <= 0 for value in x_shape + gamma_shape):
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 x/gamma extents must be positive")
        if x_shape[-len(gamma_shape) :] != gamma_shape:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: gamma shape {gamma_shape} must match "
                f"the trailing x dimensions {x_shape[-len(gamma_shape):]}"
            )
        if y_shape != x_shape:
            raise ValueError(f"[EngOp.{self.op_name()}]: y shape must match x shape {x_shape}")
        expected_rstd = self._infer_rstd_shape(x_shape, len(gamma_shape))
        if rstd_shape != expected_rstd:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: rstd shape must be {expected_rstd}, got {rstd_shape}"
            )
        if (x_dtype, gamma_dtype) not in _SUPPORTED_A5_DTYPE_PAIRS:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: unsupported A5 dtype pair "
                f"({x_dtype.name}, {gamma_dtype.name})"
            )
        if y_dtype is not x_dtype:
            raise ValueError(f"[EngOp.{self.op_name()}]: y dtype must match x dtype")
        if rstd_dtype is not DType.FP32:
            raise ValueError(f"[EngOp.{self.op_name()}]: rstd dtype must be FP32")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError(f"[EngOp.{self.op_name()}]: epsilon must be finite and non-negative")

        if not arc_config.core_config.cv_bind:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 RmsNorm requires CV binding")
        if self._effective_aiv_core_num(arc_config) <= 0:
            raise ValueError(f"[EngOp.{self.op_name()}]: AIV core count must be positive")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        (
            x_shape,
            gamma_shape,
            y_shape,
            rstd_shape,
            x_dtype,
            gamma_dtype,
            y_dtype,
            rstd_dtype,
            epsilon,
        ) = self._parse_case()
        row = math.prod(x_shape[: -len(gamma_shape)])
        col = math.prod(gamma_shape)
        arc_config = self._load_arc_config()
        tiling = replay_rms_norm_a5_tiling(
            num_row=row,
            num_col=col,
            x_dtype=x_dtype.name,
            gamma_dtype=gamma_dtype.name,
            epsilon=epsilon,
            total_core_num=self._effective_aiv_core_num(arc_config),
            total_ub_size=int(arc_config.local_mem[MemLoc.UB]),
        )
        dsl_by_dtype = {
            ("NORMAL", DType.FP32): rms_norm_normal_fp32,
            ("NORMAL", DType.FP16): rms_norm_normal_fp16,
            ("NORMAL", DType.BF16): rms_norm_normal_bf16,
            ("SPLIT_D", DType.FP32): rms_norm_split_fp32,
            ("SPLIT_D", DType.FP16): rms_norm_split_fp16,
            ("SPLIT_D", DType.BF16): rms_norm_split_bf16,
        }
        self._selected_dsl = dsl_by_dtype[(tiling.mode, x_dtype)]
        if (tiling.mode == "NORMAL" and x_dtype == DType.BF16
                and gamma_dtype == DType.FP32 and col in (4096, 8192)):
            self._selected_dsl = rmsnorm_normal_bf16_fp32_gamma
        if (tiling.mode == "SPLIT_D" and x_dtype == DType.BF16
                and gamma_dtype == DType.FP32 and col in (24576, 24640, 32768)
                and tiling.ubFactor == 8192):
            self._selected_dsl = rmsnorm_split_d_bf16_fp32_gamma
        self.costmodel_selection = CostModelSelection(
            suite=CostModelSuite.ASCEND_C_API,
            fallback_suite=CostModelSuite.ASCEND_C_API,
        )
        self._tiling_result = tiling
        self._normalized_input_shape = [row, col]
        self._normalized_gamma_shape = [col]
        self._normalized_y_shape = [row, col]
        self._normalized_rstd_shape = [row, 1]
        self._public_y_shape = y_shape
        self._public_rstd_shape = rstd_shape

        reduction_kind = {"R1": 1, "R2": 2, "R3": 3, "R4": 4}.get(
            tiling.reductionKind, 0
        )
        reduce_partial_loops = max(1, math.ceil(max(tiling.colFoldFactor, col) / 64))
        reduce_final_inputs = 2 if tiling.reductionKind == "R4" else 1
        tail_columns = col - tiling.ubLoop * tiling.ubFactor if tiling.mode == "SPLIT_D" else 0
        full_tail_pairs, tail = divmod(tail_columns, max(tiling.ubFactor, 1))
        pairs = full_tail_pairs + int(tail > 0)
        first = tiling.ubFactor // 2 + tail if 0 < tail <= tiling.ubFactor // 2 else tiling.ubFactor
        second = tiling.ubFactor // 2 if 0 < tail <= tiling.ubFactor // 2 else (tail or tiling.ubFactor)
        return {
            "ROW": row,
            "UB_LOOP": tiling.ubLoop,
            "TAIL_PAIRS": full_tail_pairs, "PAIR_CALLS": 2 * pairs,
            "FORMER_CALLS": tiling.ubLoop + pairs,
            "FIRST_COUNT": first, "SECOND_COUNT": second,
            "FIRST_POWER": tiling.ubFactor // 2 if 0 < tail <= tiling.ubFactor // 2 else tiling.ubFactor,
            "SECOND_POWER": tiling.ubFactor // 2 if tail else tiling.ubFactor,
            "COL": col,
            "NUM_CORES": tiling.useCoreNum,
            "BLOCK_FACTOR": tiling.blockFactor,
            "NUM_COL_ALIGN": tiling.numColAlign,
            "UB_FACTOR": tiling.ubFactor,
            "ROW_FACTOR": tiling.rowFactor,
            "COL_BUFFER_LENGTH": tiling.colBufferLength,
            "REDUCE_KIND": reduction_kind,
            "FOLD_POINT": tiling.colFoldFactor,
            "DTYPE_KIND": {DType.FP32: 0, DType.FP16: 1, DType.BF16: 2}[x_dtype],
            "GAMMA_KIND": {DType.FP32: 0, DType.FP16: 1, DType.BF16: 2}[gamma_dtype],
            "REDUCE_PARTIAL_LOOPS": reduce_partial_loops,
            "REDUCE_FINAL_INPUTS": reduce_final_inputs,
            "GAMMA_IS_FP32": int(gamma_dtype is DType.FP32),
            "AVG_FACTOR": tiling.avgFactor,
            "EPSILON": tiling.epsilon,
            "VFSIM_OUT_DIR": _VFSIM_OUT_DIR,
            "X_BYTES": x_dtype.size,
            "GAMMA_BYTES": gamma_dtype.size,
            "dtype_x": x_dtype,
            "dtype_gamma": gamma_dtype,
            "dtype_y": y_dtype,
            "dtype_rstd": rstd_dtype,
        }

    @property
    def operator_dsl(self):
        return getattr(self, "_selected_dsl", None)

    def branch_summary(self) -> dict[str, Any]:
        if not hasattr(self, "_tiling_result"):
            self._input_check()
            self._dynamic_shape_assign()
        tiling = self._tiling_result
        return {
            "public_shapes": {
                "x": self._parse_case()[0],
                "gamma": self._parse_case()[1],
                "y": self._public_y_shape,
                "rstd": self._public_rstd_shape,
            },
            "normalized_shape": {"row": tiling.numRow, "col": tiling.numCol},
            "dtype_branch": {
                "x": tiling.xDtype,
                "gamma": tiling.gammaDtype,
                "y": tiling.xDtype,
                "rstd": "FP32",
            },
            "mode": tiling.mode,
            "tiling_key": tiling.tiling_key,
            "reduction_kind": tiling.reductionKind,
            "launch": {"aiv": tiling.useCoreNum},
            "block_factor": tiling.blockFactor,
            "ub_factor": tiling.ubFactor,
            "row_factor": tiling.rowFactor,
            "costmodel_suite": self.costmodel_selection.suite.value,
            "costmodel_fallback_suite": self.costmodel_selection.fallback_suite.value,
        }
