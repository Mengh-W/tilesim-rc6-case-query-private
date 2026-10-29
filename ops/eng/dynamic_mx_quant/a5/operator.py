"""A5 engineering model for the default DynamicMxQuant tail-axis branch."""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.arch.loader import load_arc_config
from core.arch.names import ArchFamily
from core.backend.planning.mappings import LinearIndexMapping
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.dynamic_mx_quant.a5.dsl import dynamic_mx_quant_bf16_fp4
from ops.eng.dynamic_mx_quant.a5.tiling import replay_dynamic_mx_quant_a5_tiling


_VFSIM_OUT_DIR = str(Path(__file__).resolve().parents[4] / "output" / "vfsimulator" / "dynamic_mx_quant")


@dataclass
class DynamicMxQuantExtraParam(OperatorExtraParam):
    axis: int = -1
    round_mode: str = "rint"
    dst_type: str = "FLOAT4_E2M1"
    blocksize: int = 32
    scale_alg: int = 0
    dst_type_max: float = 0.0
    max_low_bound: float = 0.0


@op_registry.register(OpType.DynamicMxQuant, BackendType.ENG)
class EngDynamicMxQuant(EngineeringOperator):
    """BF16 -> FP4_E2M1/E8M0 model for the uniform tail-axis grid."""

    operator_dsl = dynamic_mx_quant_bf16_fp4
    extra_param_class = DynamicMxQuantExtraParam
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.DEFAULT,
    )

    @property
    def core_mapping(self):
        return LinearIndexMapping(index_order=("core_id",))

    @property
    def tiling(self):
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        cores = int(self.op_input.aiv_core_num or arc.core_config.vec_core_num)
        return replay_dynamic_mx_quant_a5_tiling(shape["input_shape"], total_core_num=cores)

    def _input_check(self):
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        if arc.arch_family is not ArchFamily.A5:
            raise ValueError("DynamicMxQuant model requires an A5 target")
        if shape["input_dtype"] is not DType.BF16:
            raise ValueError("modeled DynamicMxQuant branch requires BF16 input")
        rank = len(shape["input_shape"])
        axis = shape["axis"] + rank if shape["axis"] < 0 else shape["axis"]
        if axis != rank - 1:
            raise ValueError("modeled DynamicMxQuant branch requires the last quantization axis")
        if shape["round_mode"] != "rint":
            raise ValueError("modeled DynamicMxQuant branch requires round_mode=rint")
        if shape["dst_type"] != "FLOAT4_E2M1":
            raise ValueError("modeled DynamicMxQuant branch requires dst_type=FLOAT4_E2M1")
        if shape["blocksize"] != 32 or shape["scale_alg"] != 0:
            raise ValueError("modeled DynamicMxQuant branch requires blocksize=32 and scale_alg=0")
        if shape["dst_type_max"] != 0.0 or shape["max_low_bound"] != 0.0:
            raise ValueError("modeled default scale_alg=0 branch requires zero range attributes")
        dims = shape["input_shape"]
        if not 1 <= rank <= 7 or any(value <= 0 for value in dims):
            raise ValueError("input shape must have rank 1..7 and positive dimensions")
        if dims[-1] % 512:
            raise ValueError("current uniform tail-axis model requires the last dimension divisible by 512")

        tiling = self.tiling
        if tiling.row_tile_num != tiling.used_core_num or tiling.col_tile_num != 1:
            raise ValueError("current model requires a row-only AIV split with one column tile")
        if tiling.row_num % tiling.used_core_num or tiling.row_tail_len != tiling.row_normal_block_num:
            raise ValueError("current model requires an exactly uniform row split across AIV cores")
        if tiling.ub_col_loop_num != 1:
            raise ValueError("current model requires one UB column loop")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        rows = math.prod(shape["input_shape"][:-1]) if len(shape["input_shape"]) > 1 else 1
        col = shape["input_shape"][-1]
        self._normalized_input_shape = [rows, col]
        return {
            "ROW": rows,
            "COL": col,
            "COL_PACKED": col // 2,
            "SCALE_COL": tiling.scale_col_num,
            "USED_CORE_NUM": tiling.used_core_num,
            "ROWS_PER_CORE": tiling.row_normal_block_num,
            "ROWS_PER_UB": tiling.ub_row_normal_block_num,
            "ROW_UB_LOOPS": tiling.ub_row_loop_num,
            "COL_BLOCKS": tiling.ub_col_normal_block_num,
            "VFSIM_OUT_DIR": _VFSIM_OUT_DIR,
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "branch_id": "tail_axis_block32_bf16_fp4e2m1_rint_scale_alg0",
            "host_strategy": "DynamicMxQuantTailAxisTiling",
            "kernel": "DynamicMxQuantTailAxis<bfloat16_t,fp4x2_e2m1_t,0>",
            "tiling_key": tiling.tiling_key,
            "public_input_shape": shape["input_shape"],
            "flattened_shape": [tiling.row_num, tiling.col_num],
            "launch": {"aiv": tiling.used_core_num, "row_tiles": tiling.row_tile_num, "col_tiles": tiling.col_tile_num},
            "rows_per_core": tiling.row_normal_block_num,
            "ub_rows": {"loops": tiling.ub_row_loop_num, "normal": tiling.ub_row_normal_block_num, "tail": tiling.ub_row_tail_block_num},
            "modeled_rows_per_core": tiling.ub_row_loop_num * tiling.ub_row_normal_block_num,
            "ub_tail_upper_bound_pct": (
                (tiling.ub_row_loop_num * tiling.ub_row_normal_block_num - tiling.row_normal_block_num)
                / tiling.row_normal_block_num
                * 100.0
            ),
            "max_ub_block_num": tiling.max_ub_block_num,
            "storage_proxy": "FP4x2 output as FP8 bytes; E8M0 scale as FP8 bytes",
            "vf_proxy": "BF16/uint16 leaves use loaded VfSimulator fp16 timing forms; unsupported layout/predicate/FP4 leaves are placeholders",
            "unpriced_source_ops": [
                "VLDS_DIST_DINTLV_B16_SECOND_RESULT",
                "VSTS_UNALIGN_UPDATE_STATE",
                "VSTS_UNALIGN_POST",
                "PLT_B16_POST_UPDATE",
                "VCMP_NE",
                "VCMP_LE",
                "VCMP_EQ predicate result",
                "VSTS_DIST_PACK_B16_LAYOUT",
                "VLDS_DIST_E2B_B16_LAYOUT",
                "VINTERLEAVE",
                "VCVT_BF16_TO_FP4_E2M1_RINT",
                "VSTS_DIST_PACK4_B32_LAYOUT",
            ],
        }

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return _from_input_dict(self.op_input.input_dict)
        return _from_formal(self.op_input)


def _from_input_dict(data: dict[str, Any]) -> dict[str, Any]:
    raw_shape = data.get("input_shape", data.get("shape"))
    if raw_shape is None:
        raise ValueError("input_dict requires input_shape or shape")
    return _normalize(
        input_shape=raw_shape,
        input_dtype=data.get("input_dtype", "BF16"),
        axis=data.get("axis", -1),
        round_mode=data.get("round_mode", "rint"),
        dst_type=data.get("dst_type", "FLOAT4_E2M1"),
        blocksize=data.get("blocksize", 32),
        scale_alg=data.get("scale_alg", 0),
        dst_type_max=data.get("dst_type_max", 0.0),
        max_low_bound=data.get("max_low_bound", 0.0),
    )


def _from_formal(op_input) -> dict[str, Any]:
    if len(op_input.input_shapes or []) != 1 or len(op_input.input_dtypes or []) != 1:
        raise ValueError("formal DynamicMxQuant input requires one tensor")
    param = op_input.param or DynamicMxQuantExtraParam()
    return _normalize(
        input_shape=op_input.input_shapes[0],
        input_dtype=op_input.input_dtypes[0],
        axis=getattr(param, "axis", -1),
        round_mode=getattr(param, "round_mode", "rint"),
        dst_type=getattr(param, "dst_type", "FLOAT4_E2M1"),
        blocksize=getattr(param, "blocksize", 32),
        scale_alg=getattr(param, "scale_alg", 0),
        dst_type_max=getattr(param, "dst_type_max", 0.0),
        max_low_bound=getattr(param, "max_low_bound", 0.0),
    )


def _normalize(**raw) -> dict[str, Any]:
    dtype = raw["input_dtype"]
    if not isinstance(dtype, DType):
        dtype = DType.from_str(str(dtype).upper())
    return {
        "input_shape": [int(value) for value in raw["input_shape"]],
        "input_dtype": dtype,
        "axis": int(raw["axis"]),
        "round_mode": str(raw["round_mode"]).lower(),
        "dst_type": str(raw["dst_type"]).upper(),
        "blocksize": int(raw["blocksize"]),
        "scale_alg": int(raw["scale_alg"]),
        "dst_type_max": float(raw["dst_type_max"]),
        "max_low_bound": float(raw["max_low_bound"]),
    }


__all__ = ["DynamicMxQuantExtraParam", "EngDynamicMxQuant"]
