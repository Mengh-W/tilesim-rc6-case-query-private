# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Engineering-reachable SwiGlu model for the A5/Arch35 source kernel."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.backend.planning.mappings import LinearIndexMapping
from core.common.entity import BackendType, DType, MemLoc, OpType
from core.common.op_registry import op_registry
from core.arch.loader import load_arc_config
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.swi_glu.a5.dsl import (
    swi_glu_bf16,
    swi_glu_empty,
    swi_glu_fp16,
    swi_glu_fp32,
)
from ops.eng.swi_glu.a5.tiling import (
    empty_swi_glu_a5_tiling,
    replay_swi_glu_a5_tiling,
)


_SUPPORTED_DTYPES = {DType.FP16, DType.BF16, DType.FP32}
_VFSIM_OUT_DIR = str(Path(__file__).resolve().parents[4] / "output" / "vfsimulator" / "swi_glu")


@dataclass
class SwiGluExtraParam(OperatorExtraParam):
    """Formal-API attributes not represented directly by ``OperatorInput``."""

    dim: int = -1


@op_registry.register(OpType.Swiglu, BackendType.ENG)
class EngSwiGlu(EngineeringOperator):
    """SwiGlu A5 model for ``Swish(A) * B`` on a split input tensor."""

    extra_param_class = SwiGluExtraParam

    @property
    def core_mapping(self):
        # One task is one source ``blockIdx``. Its serial loop owns
        # ``blockIdx + k * usedCoreNum`` exactly as the Arch35 kernel does.
        return LinearIndexMapping(index_order=("core_id",))

    def _parse_public_case(self) -> tuple[list[int], list[int], DType, DType, int]:
        input_dict = self.op_input.input_dict
        if input_dict:
            shape = input_dict.get("input_shape", input_dict.get("shape"))
            if shape is None:
                raise ValueError(
                    f"[EngOp.{self.op_name()}]: input_dict requires 'input_shape' (or 'shape')"
                )
            if "input_dtype" not in input_dict:
                raise ValueError(f"[EngOp.{self.op_name()}]: input_dict requires 'input_dtype'")
            input_shape = [int(value) for value in shape]
            input_dtype = DType.from_str(str(input_dict["input_dtype"]).upper())
            output_dtype = DType.from_str(
                str(input_dict.get("output_dtype", input_dict["input_dtype"])).upper()
            )
            dim = int(input_dict.get("dim", -1))
            expected_output = self._infer_output_shape(input_shape, dim)
            raw_output = input_dict.get("output_shape")
            output_shape = (
                [int(value) for value in raw_output]
                if raw_output is not None
                else expected_output
            )
            return input_shape, output_shape, input_dtype, output_dtype, dim

        if len(self.op_input.input_shapes or []) != 1:
            raise ValueError(f"[EngOp.{self.op_name()}]: inputs len must be 1")
        if len(self.op_input.output_shapes or []) != 1:
            raise ValueError(f"[EngOp.{self.op_name()}]: outputs len must be 1")
        if len(self.op_input.input_dtypes or []) != 1:
            raise ValueError(f"[EngOp.{self.op_name()}]: input dtypes len must be 1")
        if len(self.op_input.output_dtypes or []) != 1:
            raise ValueError(f"[EngOp.{self.op_name()}]: output dtypes len must be 1")
        dim = int(getattr(self.op_input.param, "dim", -1))
        return (
            [int(value) for value in self.op_input.input_shapes[0]],
            [int(value) for value in self.op_input.output_shapes[0]],
            self.op_input.input_dtypes[0],
            self.op_input.output_dtypes[0],
            dim,
        )

    @staticmethod
    def _normalize_dim(shape: list[int], dim: int) -> int:
        if not shape:
            raise ValueError("SwiGlu input must have rank >= 1")
        rank = len(shape)
        normalized = dim + rank if dim < 0 else dim
        if normalized < 0 or normalized >= rank:
            raise ValueError(f"SwiGlu dim must be in [-{rank}, {rank - 1}], got {dim}")
        return normalized

    @classmethod
    def _infer_output_shape(cls, shape: list[int], dim: int) -> list[int]:
        normalized = cls._normalize_dim(shape, dim)
        if any(value < 0 for value in shape):
            raise ValueError(f"SwiGlu dynamic/negative dimensions are unsupported, got {shape}")
        if shape[normalized] % 2 != 0:
            raise ValueError(
                f"SwiGlu split axis length must be divisible by 2, got shape={shape}, dim={dim}"
            )
        output = list(shape)
        output[normalized] //= 2
        return output

    def _load_a5_config(self):
        arc_config = load_arc_config(self.op_input.target)
        if not arc_config.core_config.cv_bind:
            raise ValueError(f"[EngOp.{self.op_name()}]: A5 SwiGlu requires CV binding")
        if self._effective_aiv_core_num(arc_config) <= 0:
            raise ValueError(f"[EngOp.{self.op_name()}]: AIV core count must be positive")
        return arc_config

    def _effective_aiv_core_num(self, arc_config=None) -> int:
        arc_config = arc_config or load_arc_config(self.op_input.target)
        return int(self.op_input.aiv_core_num or arc_config.core_config.vec_core_num)

    def _input_check(self):
        input_shape, output_shape, input_dtype, output_dtype, dim = self._parse_public_case()
        expected_output = self._infer_output_shape(input_shape, dim)
        if output_shape != expected_output:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: output shape must be {expected_output}, got {output_shape}"
            )
        if input_dtype not in _SUPPORTED_DTYPES:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: dtype must be FP16, BF16, or FP32, got {input_dtype.name}"
            )
        if output_dtype is not input_dtype:
            raise ValueError(
                f"[EngOp.{self.op_name()}]: output dtype must match input dtype "
                f"({input_dtype.name}), got {output_dtype.name}"
            )
        self._load_a5_config()

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        input_shape, output_shape, dtype_x, dtype_y, dim = self._parse_public_case()
        normalized_dim = self._normalize_dim(input_shape, dim)
        row = math.prod(input_shape[:normalized_dim])
        combined_col = math.prod(input_shape[normalized_dim:])
        col = combined_col // 2

        arc_config = self._load_a5_config()
        vec_capacity = self._effective_aiv_core_num(arc_config)
        if math.prod(input_shape) == 0:
            tiling = empty_swi_glu_a5_tiling(dtype=dtype_x.name, total_core_num=vec_capacity)
            selected_dsl = swi_glu_empty
        else:
            tiling = replay_swi_glu_a5_tiling(
                row_len=row,
                col_len=col,
                dtype=dtype_x.name,
                total_core_num=vec_capacity,
                total_ub_size=int(arc_config.local_mem[MemLoc.UB]),
            )
            selected_dsl = {
                DType.FP16: swi_glu_fp16,
                DType.BF16: swi_glu_bf16,
                DType.FP32: swi_glu_fp32,
            }[dtype_x]

        self._selected_dsl = selected_dsl
        self._tiling_result = tiling
        self._normalized_dim = normalized_dim
        self._normalized_input_shape = [row, col * 2]
        self._normalized_output_shape = [row, col]
        self._public_output_shape = output_shape
        if dtype_x is DType.BF16 and tiling.totalTileNum:
            dynamic_placeholders = 0
            align_elements = 32 // int(dtype_x.size)
            for row_tile in range(tiling.rowTileNum):
                row_count = min(tiling.baseRowLen, row - row_tile * tiling.baseRowLen)
                for col_tile in range(tiling.colTileNum):
                    col_count = min(tiling.baseColLen, col - col_tile * tiling.baseColLen)
                    aligned_col = (
                        (col_count + align_elements - 1) // align_elements * align_elements
                    )
                    dynamic_placeholders += 3 * (
                        (row_count * aligned_col + 63) // 64
                    )
            self._vf_placeholder_metrics = {
                "static_nodes": 3,
                "source_op_count": 2,
                "dynamic_executions": dynamic_placeholders,
            }
        else:
            self._vf_placeholder_metrics = {
                "static_nodes": 0,
                "source_op_count": 0,
                "dynamic_executions": 0,
            }

        dtype_bytes = int(dtype_x.size)
        return {
            "ROW": row,
            "COL": col,
            "BASE_ROW_LEN": tiling.baseRowLen,
            "BASE_COL_LEN": tiling.baseColLen,
            "ALIGNED_BASE_COL_LEN": tiling.alignedBaseColLen,
            "ROW_TILE_NUM": tiling.rowTileNum,
            "COL_TILE_NUM": tiling.colTileNum,
            "TOTAL_TILE_NUM": tiling.totalTileNum,
            "USED_CORE_NUM": tiling.usedCoreNum,
            "BUFFER_NUM": max(1, tiling.isDoubleBuffer),
            "ALIGN_ELEMENTS": 32 // dtype_bytes,
            "VFSIM_OUT_DIR": _VFSIM_OUT_DIR,
            "dtype_x": dtype_x,
            "dtype_y": dtype_y,
        }

    @property
    def operator_dsl(self):
        return getattr(self, "_selected_dsl", None)
