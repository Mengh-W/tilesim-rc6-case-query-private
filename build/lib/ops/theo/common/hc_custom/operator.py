# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.

from typing import Any
from core.common import BackendType, DType, OpType, op_registry
from core.pipeline.tilesim_theo.theo_operator import TheoreticalOperator

from .dsl import hc_post_triton, hc_pre, hc_pre_triton, hc_tilelang_post, hc_tilelang_pre_fused, hc_tilelang_pre_gemm, hc_unfused

def _dtype_from_inputs(op_input, default=DType.BF16):
    return op_input.input_dtypes[0] if op_input.input_dtypes else default

def _shape_t_hc_d(op_input) -> tuple[Any, Any, Any]:
    layout = op_input.layout_format
    shape = op_input.input_shapes[0]
    if layout is not None and layout.get("input", {}).get("x") == ["b", "s", "m", "d"]:
        return shape[0] * shape[1], shape[2], shape[3]
    return shape[0], shape[1], shape[2]

def _hc_dynamic_shape(op_input, *, token_symbol: str = "T") -> dict[str, Any]:
    shape_t, shape_hc, shape_d = _shape_t_hc_d(op_input)
    dyn = {
        token_symbol: shape_t,
        "N": shape_t,
        "HC": shape_hc,
        "D": shape_d,
        "HC_2": shape_hc * shape_hc,
        "MIX_HC": shape_hc * (shape_hc + 2),
        "HC_D": shape_hc * shape_d,
        "HC_HC": shape_hc * shape_hc,
        "dtype": _dtype_from_inputs(op_input),
    }
    if token_symbol != "T":
        dyn["T"] = shape_t
    return dyn

@op_registry.register(OpType.HcPre, BackendType.THEO)
class TheoHcPre(TheoreticalOperator):
    operator_dsl = hc_pre

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return _hc_dynamic_shape(self.op_input, token_symbol="T_LEN")

@op_registry.register(OpType.HcPreTriton, BackendType.THEO)
class TheoHcPreTriton(TheoreticalOperator):
    operator_dsl = hc_pre_triton

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return _hc_dynamic_shape(self.op_input, token_symbol="T_LEN")

@op_registry.register(OpType.HcPostTriton, BackendType.THEO)
class TheoHcPostTriton(TheoreticalOperator):
    operator_dsl = hc_post_triton

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return _hc_dynamic_shape(self.op_input, token_symbol="T_LEN")

@op_registry.register(OpType.HcTilelang, BackendType.THEO)
class TheoHcTilelang(TheoreticalOperator):
    operator_dsl = [hc_tilelang_pre_gemm, hc_tilelang_pre_fused, hc_tilelang_post]

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return _hc_dynamic_shape(self.op_input)

@op_registry.register(OpType.HcUnfused, BackendType.THEO)
class TheoHcUnfused(TheoreticalOperator):
    operator_dsl = hc_unfused

    def _input_check(self):
        pass

    def _dynamic_shape_assign(self) -> dict[str, Any]:
        return _hc_dynamic_shape(self.op_input)
