"""A5 engineering model for the MXFP4 QuantBatchMatmulV3 branch."""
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
from ops.eng.quant_batch_matmul_v3.a5.dsl import quant_batch_matmul_v3_mxfp4
from ops.eng.quant_batch_matmul_v3.a5.tiling import replay_a5_mx_basic_tiling


@dataclass
class QuantBatchMatmulV3ExtraParam(OperatorExtraParam):
    transpose_x1: bool = False
    transpose_x2: bool = True
    x1_dtype: str = "FLOAT4_E2M1"
    x2_dtype: str = "FLOAT4_E2M1"
    scale_dtype: str = "FLOAT8_E8M0"
    pertoken_scale_dtype: str = "FLOAT8_E8M0"
    output_dtype: str = "FLOAT32"
    has_offset: bool = False
    has_bias: bool = False
    model_notes: list[str] = field(default_factory=list)


@op_registry.register(OpType.QuantBatchMatmulV3, BackendType.ENG)
class EngQuantBatchMatmulV3(EngineeringOperator):
    """Source-grounded MXFP4, no-bias, rank-2 CMCT basic-API subset."""

    operator_dsl = quant_batch_matmul_v3_mxfp4
    extra_param_class = QuantBatchMatmulV3ExtraParam
    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.DEFAULT,
    )

    @property
    def tiling(self):
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        cores = int(self.op_input.aic_core_num or arc.core_config.cube_core_num)
        return replay_a5_mx_basic_tiling(shape["m"], shape["n"], shape["k"], cores)

    @property
    def core_mapping(self):
        def qbmm_mapping(ctx: MappingContext) -> CoreBinding:
            index = dict(zip(ctx.index_names, ctx.index))
            logical = int(index.get("mi", 0)) * int(ctx.ranges[1]) + int(index.get("ni", 0))
            return CoreBinding(cv_group=logical % max(1, ctx.cv_group_num))

        qbmm_mapping.__name__ = "qbmm_mx_asw_row_major"
        return qbmm_mapping

    def _input_check(self):
        shape = self._shape_values()
        arc = load_arc_config(self.op_input.target)
        if arc.arch_family is not ArchFamily.A5:
            raise ValueError("QuantBatchMatmulV3 MXFP4 model requires an A5 target")
        if shape["transpose_x1"] or not shape["transpose_x2"]:
            raise ValueError("modeled MXFP4 branch requires transpose_x1=false and transpose_x2=true")
        if shape["x1_dtype"] != "FLOAT4_E2M1" or shape["x2_dtype"] != "FLOAT4_E2M1":
            raise ValueError("modeled MX branch requires FLOAT4_E2M1 x1/x2")
        if shape["scale_dtype"] != "FLOAT8_E8M0" or shape["pertoken_scale_dtype"] != "FLOAT8_E8M0":
            raise ValueError("MX scale and per-token scale must use FLOAT8_E8M0")
        if shape["output_dtype"] not in {"FLOAT32", "FP32"}:
            raise ValueError("modeled no-epilogue branch requires FLOAT32 output")
        if shape["has_offset"] or shape["has_bias"]:
            raise ValueError("offset and bias are outside the modeled MXFP4 subset")
        if min(shape["m"], shape["n"], shape["k"]) <= 0 or shape["k"] % 64:
            raise ValueError("M/N/K must be positive and K must be divisible by the MX group size 64")
        expected_scale = [shape["n"], shape["k"] // 64, 2]
        expected_pertoken = [shape["m"], shape["k"] // 64, 2]
        if shape["scale_shape"] != expected_scale:
            raise ValueError(f"scale shape must be {expected_scale}")
        if shape["pertoken_scale_shape"] != expected_pertoken:
            raise ValueError(f"per-token scale shape must be {expected_pertoken}")
        if shape["output_shape"] != [shape["m"], shape["n"]]:
            raise ValueError(f"output shape must be {[shape['m'], shape['n']]}")

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "M": shape["m"],
            "N": shape["n"],
            "K": shape["k"],
            "K_PACKED": shape["k"] // 2,
            "K_GROUPS": shape["k"] // 64,
            "BASE_M": tiling.base_m,
            "BASE_N": tiling.base_n,
            "BASE_K": tiling.base_k,
            "K_L1": tiling.k_l1,
            "M_TILES": tiling.m_tiles,
            "N_TILES": tiling.n_tiles,
            "K_L1_TILES": tiling.k_l1_tiles,
            "K_L0_PER_L1": tiling.step_k,
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._shape_values()
        tiling = self.tiling
        return {
            "branch_id": "mxfp4_pergroup_nd_nd_tn_no_bias_fp32_cmct",
            "host_strategy": "MX_BASIC_API_ASW",
            "kernel": "QbmmMxBasicApiKernel",
            "runtime_gate": "TPL_APILEVEL_BASIC; devkit >= 9.1 may select BLAZE instead",
            "logical_shape": {key: shape[key] for key in ("m", "n", "k")},
            "base_block": [tiling.base_m, tiling.base_n, tiling.base_k],
            "k_l1": tiling.k_l1,
            "scale_k_l1": tiling.scale_k_l1,
            "tile_grid": [tiling.m_tiles, tiling.n_tiles],
            "used_core_num": tiling.used_core_num,
            "db_l0c": tiling.db_l0c,
            "storage_proxy": "FP4x2 as FP8 bytes; two E8M0 scales as FP16 bytes",
        }

    def _shape_values(self) -> dict[str, Any]:
        if self.op_input.input_dict:
            return _from_dict(self.op_input.input_dict)
        return _from_formal(self.op_input)


def _from_dict(data: dict[str, Any]) -> dict[str, Any]:
    shapes = data.get("shapes")
    if shapes is not None:
        if len(shapes) != 4:
            raise ValueError("shapes must contain x1, x2, scale and per-token scale")
        x1, x2, scale, pertoken = ([int(v) for v in item] for item in shapes)
    else:
        x1 = [int(v) for v in data["x1_shape"]]
        x2 = [int(v) for v in data["x2_shape"]]
        scale = [int(v) for v in data["scale_shape"]]
        pertoken = [int(v) for v in data["pertoken_scale_shape"]]
    if len(x1) != 2 or len(x2) != 2:
        raise ValueError("modeled x1/x2 tensors must be rank 2")
    m, k = x1
    n, k2 = x2
    if k2 != k:
        raise ValueError("x1 and transposed x2 must share K")
    return {
        "m": m,
        "n": n,
        "k": k,
        "scale_shape": scale,
        "pertoken_scale_shape": pertoken,
        "output_shape": [int(v) for v in data.get("output_shape", [m, n])],
        "transpose_x1": bool(data.get("transpose_x1", False)),
        "transpose_x2": bool(data.get("transpose_x2", True)),
        "x1_dtype": str(data.get("x1_dtype", "FLOAT4_E2M1")).upper(),
        "x2_dtype": str(data.get("x2_dtype", "FLOAT4_E2M1")).upper(),
        "scale_dtype": str(data.get("scale_dtype", "FLOAT8_E8M0")).upper(),
        "pertoken_scale_dtype": str(data.get("pertoken_scale_dtype", "FLOAT8_E8M0")).upper(),
        "output_dtype": str(data.get("output_dtype", "FLOAT32")).upper(),
        "has_offset": bool(data.get("has_offset", False)),
        "has_bias": bool(data.get("has_bias", False)),
    }


def _from_formal(op_input) -> dict[str, Any]:
    if len(op_input.input_shapes or []) != 4:
        raise ValueError("formal MXFP4 metadata requires four inputs")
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
