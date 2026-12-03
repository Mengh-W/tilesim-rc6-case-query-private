# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A5 MatMulV3 implementation for the engineering MatMul operator."""
from dataclasses import dataclass
from typing import Any

from core.arch.loader import load_arc_config
from core.backend.planning.core_mapping import CoreBinding, MappingContext
from core.common.backend_config import CostModelSelection, CostModelSuite
from core.common.entity import DType
from core.pipeline.basic_operator import StrictOperatorExtraParam
from core.pipeline.tilesim_eng.eng_operator import EngineeringOperator
from ops.eng.matmul_l0.input_normalization import normalize_matmul_input
from ops.eng.matmul_l0.a5.dsl import mat_mul_v3_bf16_tn
from ops.eng.matmul_l0.a5.tiling import replay_mat_mul_v3_a5_tiling


@dataclass
class MatMulV3ExtraParam(StrictOperatorExtraParam):
    transpose_x1: bool = False
    transpose_x2: bool = False
    has_bias: bool = False


class EngMatmulL0A5(EngineeringOperator):
    extra_param_class = MatMulV3ExtraParam

    costmodel_selection = CostModelSelection(
        suite=CostModelSuite.ASCEND_C_API,
        fallback_suite=CostModelSuite.DEFAULT,
    )

    @classmethod
    def op_input_convert(cls, op_input):
        op_input = normalize_matmul_input(op_input)
        if op_input.get('input_dict'):
            op_input = dict(op_input)
            extra = dict(op_input.get('extra_param') or {})
            named = {k.lower(): v for k, v in op_input['input_dict'].items()}
            if 'transpose_x2' not in named:
                extra.setdefault('transpose_x2', True)
            op_input['extra_param'] = extra
        return super().op_input_convert(op_input)

    @property
    def operator_dsl(self):
        return mat_mul_v3_bf16_tn

    @property
    def core_mapping(self):

        def matmul_v3_mapping(ctx: MappingContext) -> CoreBinding:
            index = dict(zip(ctx.index_names, ctx.index))
            linear = (
                (int(index.get("mi", 0)) * int(ctx.ranges[1]) + int(index.get("ni", 0)))
                * int(ctx.ranges[2]) + int(index.get("sk", 0))
            )
            return CoreBinding(cv_group=linear % max(1, ctx.cv_group_num))

        matmul_v3_mapping.__name__ = "matmul_v3_aswt_row_major"
        return matmul_v3_mapping

    @property
    def tiling(self):
        shape = self._a5_shape_values()
        arc = load_arc_config(self.op_input.target)
        cores = int(self.op_input.aic_core_num or arc.core_config.cube_core_num)
        return replay_mat_mul_v3_a5_tiling(shape["m"], shape["n"], shape["k"], cores)

    def _input_check(self):
        self._a5_input_check()

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        shape = self._a5_shape_values()
        tiling = self.tiling
        k_per_split = (shape["k"] + tiling.split_k - 1) // tiling.split_k
        return {
            "M": shape["m"],
            "N": shape["n"],
            "K": shape["k"],
            "BASE_M": tiling.base_m,
            "BASE_N": tiling.base_n,
            "BASE_K": tiling.base_k,
            "K_L1": tiling.k_l1,
            "M_TILES": tiling.m_tiles,
            "N_TILES": tiling.n_tiles,
            "K_L1_TILES": (k_per_split + tiling.k_l1 - 1) // tiling.k_l1,
            "K_L0_PER_L1": tiling.step_k,
            "SPLIT_K": tiling.split_k,
            "K_PER_SPLIT": k_per_split,
            "L1_BUFFERS": 2,
            "L0_BUFFERS": 2,
        }

    def branch_summary(self) -> dict[str, Any]:
        shape = self._a5_shape_values()
        tiling = self.tiling
        return {
            "branch_id": "bf16_nd_nd_tn_no_bias",
            "host_strategy": tiling.strategy,
            "kernel_model": tiling.kernel_model,
            "full_load": tiling.full_load,
            "api_level": "TENSOR_LEVEL",
            "logical_shape": {key: shape[key] for key in ("m", "n", "k")},
            "base_block": [tiling.base_m, tiling.base_n, tiling.base_k],
            "k_l1": tiling.k_l1,
            "split_k": tiling.split_k,
            "single_core_k": (shape["k"] + tiling.split_k - 1) // tiling.split_k,
            "tile_grid": [tiling.m_tiles, tiling.n_tiles, tiling.split_k],
            "used_core_num": tiling.used_core_num,
            "l0c2out": tiling.l0c2out,
            "input_buffer_slots": {"L1": 2, "L0A": 2, "L0B": 2},
            "model_scope": "A5 BF16 rank-2 ND/ND, transpose_x1=false, transpose_x2=true, no bias",
            "stream_k_note": (
                "Stream-K split cube work is modeled; FP32 workspace staging and the AIV reduction are not yet priced"
                if tiling.kernel_model == "STREAM_K"
                else ""
            ),
        }

    def _a5_input_check(self) -> None:
        shape = self._a5_shape_values()
        if any(type(shape[key]) is not bool for key in ('transpose_x1', 'transpose_x2', 'has_bias')):
            raise ValueError('MatMul transpose and bias flags must be bool')
        if shape["transpose_x1"] or not shape["transpose_x2"]:
            raise ValueError("A5 MatMulV3 model requires transpose_x1=false and transpose_x2=true")
        if shape["input_dtype"] is not DType.BF16 or shape["output_dtype"] is not DType.BF16:
            raise ValueError("modeled A5 MatMulV3 branch requires BF16 inputs and BF16 output")
        if shape["has_bias"]:
            raise ValueError("bias is outside the modeled A5 MatMulV3 subset")
        if min(shape["m"], shape["n"], shape["k"]) <= 0:
            raise ValueError("M, N and K must be positive")
        if shape["k"] % 16:
            raise ValueError("modeled A5 MatMulV3 branch requires K divisible by 16")
        if shape["output_shape"] != [shape["m"], shape["n"]]:
            raise ValueError(f"output shape must be {[shape['m'], shape['n']]}")

    def _a5_shape_values(self) -> dict[str, Any]:
        data = self.op_input.input_dict or {}
        if data:
            shapes = data.get("shapes")
            if shapes is None:
                shapes = [data.get("x1_shape"), data.get("x2_shape")]
            if len(shapes) != 2 or any(item is None or len(item) != 2 for item in shapes):
                raise ValueError("A5 MatMulV3 input_dict requires two rank-2 shapes")
            x1, x2 = ([int(v) for v in item] for item in shapes)
            m, k = x1
            n, k2 = x2
            if k2 != k:
                raise ValueError("x1 and transposed x2 must share K")
            input_dtype = _dtype(data.get("input_dtype", "BF16"))
            output_dtype = _dtype(data.get("output_dtype", "BF16"))
            return {
                "m": m, "n": n, "k": k,
                "input_dtype": input_dtype,
                "output_dtype": output_dtype,
                "output_shape": [int(v) for v in data.get("output_shape", [m, n])],
                "transpose_x1": data.get("transpose_x1", getattr(self.op_input.param, "transpose_x1", False)),
                "transpose_x2": data.get("transpose_x2", getattr(self.op_input.param, "transpose_x2", True)),
                "has_bias": data.get("has_bias", getattr(self.op_input.param, "has_bias", False)),
            }

        if len(self.op_input.input_shapes or []) != 2:
            raise ValueError("A5 MatMulV3 formal input requires two tensors")
        x1, x2 = self.op_input.input_shapes
        param = self.op_input.param or MatMulV3ExtraParam()
        trans_a = getattr(param, "transpose_x1", False)
        trans_b = getattr(param, "transpose_x2", False)
        m, k = (x1[1], x1[0]) if trans_a else (x1[0], x1[1])
        k2, n = (x2[1], x2[0]) if trans_b else (x2[0], x2[1])
        if k2 != k:
            raise ValueError("MatMulV3 effective K dimensions must match")
        return {
            "m": int(m), "n": int(n), "k": int(k),
            "input_dtype": self.op_input.input_dtypes[0],
            "output_dtype": self.op_input.output_dtypes[0],
            "output_shape": [int(v) for v in self.op_input.output_shapes[0]],
            "transpose_x1": trans_a, "transpose_x2": trans_b,
            "has_bias": getattr(param, "has_bias", False),
        }


def _dtype(value: Any) -> DType:
    return value if isinstance(value, DType) else DType.from_str(str(value).upper())
