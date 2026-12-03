"""A5 engineering model for MXFP8 TransposeQuantBatchMatMul."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from core.arch.loader import load_arc_config
from core.arch.names import ArchFamily
from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import BackendType, DType, OpType
from core.common.op_registry import op_registry
from core.pipeline.basic_operator import OperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.transpose_quant_batch_mat_mul.a5.dsl import transpose_quant_batch_mat_mul_mxfp8
from ops.eng.transpose_quant_batch_mat_mul.a5.tiling import replay_tqbmm_mxfp8_tiling


@dataclass
class TransposeQuantBatchMatMulExtraParam(OperatorExtraParam):
    dtype: str = "BF16"
    group_size: int = 32
    perm_x1: list[int] = field(default_factory=lambda: [1, 0, 2])
    perm_x2: list[int] = field(default_factory=lambda: [0, 1, 2])
    perm_y: list[int] = field(default_factory=lambda: [1, 0, 2])
    batch_split_factor: int = 1
    x1_dtype: str = "FLOAT8_E4M3FN"
    x2_dtype: str = "FLOAT8_E4M3FN"
    x1_scale_dtype: str = "FLOAT8_E8M0"
    x2_scale_dtype: str = "FLOAT8_E8M0"
    has_bias: bool = False
    model_notes: list[str] = field(default_factory=list)


@op_registry.register(OpType.TransposeQuantBatchMatMul, BackendType.ENG)
class EngTransposeQuantBatchMatMul(EngineeringOperator):
    """Default-permutation, no-bias MXFP8 BASE-template subset on A5."""

    operator_dsl = transpose_quant_batch_mat_mul_mxfp8
    extra_param_class = TransposeQuantBatchMatMulExtraParam
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.DEFAULT,
    )

    @property
    def tiling(self):
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        cores = int(self.op_input.aic_core_num or arc.core_config.cube_core_num)
        return replay_tqbmm_mxfp8_tiling(
            shape["batch"], shape["m"], shape["n"], shape["k"], cores
        )

    @property
    def core_mapping(self):
        def tqbmm_mapping(ctx: MappingContext) -> CoreBinding:
            index = dict(zip(ctx.index_names, ctx.index))
            b = int(index.get("bi", 0))
            mi = int(index.get("mi", 0))
            ni = int(index.get("ni", 0))
            logical = (b * int(ctx.ranges[1]) + mi) * int(ctx.ranges[2]) + ni
            return CoreBinding(cv_group=logical % max(1, ctx.cv_group_num))

        tqbmm_mapping.__name__ = "tqbmm_mxfp8_asw"
        return tqbmm_mapping

    def _input_check(self):
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        if arc.arch_family is not ArchFamily.A5:
            raise ValueError("TransposeQuantBatchMatMul MXFP8 model requires an A5 target")
        if shape["perm_x1"] != [1, 0, 2] or shape["perm_x2"] != [0, 1, 2] or shape["perm_y"] != [1, 0, 2]:
            raise ValueError("modeled branch requires perm_x1=[1,0,2], perm_x2=[0,1,2], perm_y=[1,0,2]")
        if shape["batch_split_factor"] != 1:
            raise ValueError("modeled public branch requires batch_split_factor=1")
        if shape["group_size"] != 32:
            raise ValueError("MXFP8 group_size must be 32")
        if shape["x1_dtype"] != "FLOAT8_E4M3FN" or shape["x2_dtype"] != "FLOAT8_E4M3FN":
            raise ValueError("MXFP8 x1/x2 must use FLOAT8_E4M3FN")
        if shape["x1_scale_dtype"] != "FLOAT8_E8M0" or shape["x2_scale_dtype"] != "FLOAT8_E8M0":
            raise ValueError("MXFP8 x1_scale/x2_scale must use FLOAT8_E8M0")
        if shape["output_dtype"] not in {"BF16", "BFLOAT16", "DT_BF16"}:
            raise ValueError("modeled benchmark branch requires BF16 output")
        if shape["has_bias"]:
            raise ValueError("bias is reserved and outside the modeled branch")
        if shape["k"] % 64:
            raise ValueError("MXFP8 K must be divisible by 64")
        expected_x1_scale = [shape["m"], shape["batch"], shape["k"] // 64, 2]
        expected_x2_scale = [shape["batch"], shape["k"] // 64, shape["n"], 2]
        if shape["x1_scale_shape"] != expected_x1_scale:
            raise ValueError(f"x1_scale shape must be {expected_x1_scale}")
        if shape["x2_scale_shape"] != expected_x2_scale:
            raise ValueError(f"x2_scale shape must be {expected_x2_scale}")
        if shape["output_shape"] != [shape["m"], shape["batch"], shape["n"]]:
            raise ValueError(f"output shape must be {[shape['m'], shape['batch'], shape['n']]}")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "B": shape["batch"], "M": shape["m"], "N": shape["n"], "K": shape["k"],
            "K_GROUPS": shape["k"] // 64,
            "BASE_M": tiling.base_m, "BASE_N": tiling.base_n, "BASE_K": tiling.base_k,
            "K_L1": tiling.k_l1, "B_TILES": shape["batch"],
            "M_TILES": tiling.m_tiles, "N_TILES": tiling.n_tiles,
            "K_L1_TILES": tiling.k_l1_tiles, "K_L0_PER_L1": tiling.step_k,
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "branch_id": "mxfp8_e4m3_e8m0_default_perms_no_bias_bf16",
            "host_strategy": "BASE_ASW",
            "kernel": "TransposeQuantBatchMatMulAswKernel",
            "logical_shape": {key: shape[key] for key in ("batch", "m", "n", "k")},
            "permutations": {key: shape[key] for key in ("perm_x1", "perm_x2", "perm_y")},
            "base_block": [tiling.base_m, tiling.base_n, tiling.base_k],
            "l1_depth": [tiling.depth_a1, tiling.depth_b1],
            "k_l1": tiling.k_l1,
            "scale_factors": [tiling.scale_factor_a, tiling.scale_factor_b],
            "tile_grid": [shape["batch"], tiling.m_tiles, tiling.n_tiles],
            "used_core_num": tiling.used_core_num,
            "storage_proxy": "each trailing E8M0 byte pair is represented by one FP16 storage unit",
        }

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return _from_dict(self.op_input.input_dict)
        return _from_formal(self.op_input)


def _from_dict(data: dict[str, Any]) -> dict[str, Any]:
    shapes = data.get("shapes")
    if shapes is None or len(shapes) != 4:
        raise ValueError("shapes must contain x1, x2, x1_scale and x2_scale")
    x1, x2, x1_scale, x2_scale = ([int(v) for v in item] for item in shapes)
    if len(x1) != 3 or len(x2) != 3:
        raise ValueError("x1 and x2 must be rank 3")
    m, batch, k = x1
    batch2, k2, n = x2
    if batch2 != batch or k2 != k:
        raise ValueError("x1/x2 must share batch and K under the default permutations")
    return {
        "batch": batch, "m": m, "n": n, "k": k,
        "x1_scale_shape": x1_scale, "x2_scale_shape": x2_scale,
        "output_shape": [int(v) for v in data.get("output_shape", [m, batch, n])],
        "output_dtype": str(data.get("dtype", data.get("output_dtype", "BF16"))).upper(),
        "group_size": int(data.get("group_size", 32)),
        "perm_x1": [int(v) for v in data.get("perm_x1", [1, 0, 2])],
        "perm_x2": [int(v) for v in data.get("perm_x2", [0, 1, 2])],
        "perm_y": [int(v) for v in data.get("perm_y", [1, 0, 2])],
        "batch_split_factor": int(data.get("batch_split_factor", 1)),
        "x1_dtype": str(data.get("x1_dtype", "FLOAT8_E4M3FN")).upper(),
        "x2_dtype": str(data.get("x2_dtype", "FLOAT8_E4M3FN")).upper(),
        "x1_scale_dtype": str(data.get("x1_scale_dtype", "FLOAT8_E8M0")).upper(),
        "x2_scale_dtype": str(data.get("x2_scale_dtype", "FLOAT8_E8M0")).upper(),
        "has_bias": bool(data.get("has_bias", False)),
    }


def _from_formal(op_input) -> dict[str, Any]:
    if len(op_input.input_shapes or []) != 4:
        raise ValueError("formal MXFP8 metadata requires four non-bias inputs")
    attrs = vars(op_input.param) if op_input.param is not None else {}
    data = {
        "shapes": op_input.input_shapes,
        "output_shape": (op_input.output_shapes or [[]])[0],
        **{key: value for key, value in attrs.items() if value is not None},
    }
    if op_input.output_dtypes:
        dtype = op_input.output_dtypes[0]
        data["output_dtype"] = dtype.desc if isinstance(dtype, DType) else str(dtype)
    return _from_dict(data)


__all__ = ["EngTransposeQuantBatchMatMul", "TransposeQuantBatchMatMulExtraParam"]
