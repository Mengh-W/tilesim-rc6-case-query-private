# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_count_mode
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_compound_unary,
    lower_continuous_unary,
    lower_mask_unary,
    lower_reg_sqrt,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SQRT, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_sqrt(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_sqrt` 的职责。"""
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        algo = tile_op.attrs.get("algo", "INTRINSIC")
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            if algo not in {"INTRINSIC", "PRECISION_1ULP_FTZ_TRUE"}:
                raise NotImplementedError(
                    "A5 Sqrt compound precision modes are currently represented for the count overload"
                )
            return lower_mask_unary(
                tile_op, api_name="Sqrt", terminal=VInst.VSQRT, lowerer=lower_reg_sqrt,
                supported={DType.FP16, DType.FP32},
            )
        if algo not in {"INTRINSIC", "PRECISION_1ULP_FTZ_TRUE"}:
            return _lower_a5_precision_sqrt(tile_op, algo)
        return lower_continuous_unary(
            tile_op, api_name="Sqrt", terminal=VInst.VSQRT, lowerer=lower_reg_sqrt,
            supported={DType.FP16, DType.FP32},
        )
    return lower_count_mode(
        tile_op, VInst.VSQRT, supported={DType.FP16, DType.FP32}, operand_kind="unary"
    )


def _lower_a5_precision_sqrt(tile_op: TileOpEntity, algo: str) -> TileOpLatency:
    dtype = tile_op.i_operand[0].data_type_str if tile_op.i_operand else None
    if algo == "FAST_INVERSE":
        supported = {DType.FP32}
        source_op = "SqrtFastInverseImpl"
    elif algo == "PRECISION_0ULP_FTZ_FALSE":
        supported = {DType.FP32}
        source_op = "SqrtFastInverseImpl"
    elif algo == "PRECISION_1ULP_FTZ_FALSE":
        supported = {DType.FP16}
        source_op = "SqrtImpl<PRECISION_1ULP_FTZ_FALSE>"
    else:
        raise NotImplementedError(f"A5 Sqrt algorithm {algo!r} is not supported by dav_c310")
    return lower_continuous_compound_unary(
        tile_op,
        api_name="Sqrt",
        terminal=VInst.VSQRT,
        source_op=source_op,
        supported=supported,
        config={"algo": algo, "dtype": dtype.name if isinstance(dtype, DType) else None},
    )


__all__ = ["ascend_c_api_sqrt"]
