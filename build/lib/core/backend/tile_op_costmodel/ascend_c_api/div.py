# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import (
    is_last_axis_broadcast_binary,
    lower_count_mode,
    lower_legacy_broadcast,
    lower_mask_mode,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_binary,
    lower_continuous_compound_binary,
    lower_mask_binary,
    lower_reg_div,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.DIV, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_div(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_div` 的职责。"""
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        algo = tile_op.attrs.get("algo", "INTRINSIC")
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            if algo not in {"INTRINSIC", "PRECISION_1ULP_FTZ_TRUE"}:
                raise NotImplementedError(
                    "A5 Div compound precision modes are currently represented for the count overload"
                )
            return lower_mask_binary(
                tile_op, api_name="Div", terminal=VInst.VDIV, lowerer=lower_reg_div,
                supported={DType.INT16, DType.INT32, DType.FP16, DType.FP32},
            )
        if algo not in {"INTRINSIC", "PRECISION_1ULP_FTZ_TRUE"}:
            return _lower_a5_precision_div(tile_op, algo)
        return lower_continuous_binary(
            tile_op, api_name="Div", terminal=VInst.VDIV, lowerer=lower_reg_div,
            supported={
                DType.INT16,
                DType.INT32,
                DType.INT64,
                DType.UINT64,
                DType.FP16,
                DType.FP32,
            },
        )
    if tile_op.attrs.get("overload") == "mask":
        return lower_mask_mode(
            tile_op, VInst.VDIV, supported={DType.FP16, DType.FP32}, operand_kind="binary"
        )
    if is_last_axis_broadcast_binary(tile_op):
        return lower_legacy_broadcast(tile_op)
    return lower_count_mode(
        tile_op, VInst.VDIV, supported={DType.FP16, DType.FP32}, operand_kind="binary"
    )


def _lower_a5_precision_div(tile_op: TileOpEntity, algo: str) -> TileOpLatency:
    dtype = tile_op.i_operand[0].data_type_str if tile_op.i_operand else None
    if algo in {"DIFF_COMPENSATION", "PRECISION_0ULP_FTZ_TRUE"}:
        supported = {DType.FP32}
        source_op = "DivPrecisionImpl"
    elif algo == "PRECISION_0ULP_FTZ_FALSE":
        supported = {DType.FP32}
        source_op = "DivIEEE754FloatImpl<is0ULP=true>"
    elif algo == "PRECISION_1ULP_FTZ_FALSE":
        supported = {DType.FP16, DType.FP32}
        source_op = (
            "DivIEEE754HalfImpl" if dtype is DType.FP16
            else "DivIEEE754FloatImpl<is0ULP=false>"
        )
    else:
        raise NotImplementedError(f"A5 Div algorithm {algo!r} is not supported by dav_c310")
    return lower_continuous_compound_binary(
        tile_op,
        api_name="Div",
        terminal=VInst.VDIV,
        source_op=source_op,
        supported=supported,
        config={"algo": algo, "source_mode": "DivSpecificMode"},
    )


__all__ = ["ascend_c_api_div"]
