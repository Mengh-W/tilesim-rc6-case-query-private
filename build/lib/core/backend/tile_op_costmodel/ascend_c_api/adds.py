# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_count_mode
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_scalar,
    lower_continuous_tensor_scalar,
    lower_mask_scalar,
    lower_reg_add,
    lower_reg_adds,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.ADDS, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_adds(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_adds` 的职责。"""
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        supported = {
            DType.UINT8,
            DType.INT8,
            DType.INT16,
            DType.BF16,
            DType.INT32,
            DType.FP16,
            DType.FP32,
            DType.INT64,
            DType.UINT64,
        }
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            return lower_mask_scalar(
                tile_op, api_name="Adds", terminal=VInst.VADDS, lowerer=lower_reg_adds,
                supported={DType.INT16, DType.INT32, DType.FP16, DType.FP32},
            )
        if len(tile_op.i_operand) == 2:
            return lower_continuous_tensor_scalar(
                tile_op, api_name="Adds", terminal=VInst.VADD, lowerer=lower_reg_add,
                supported=supported,
            )
        return lower_continuous_scalar(
            tile_op, api_name="Adds", terminal=VInst.VADDS, lowerer=lower_reg_adds,
            supported=supported,
        )
    return lower_count_mode(
        tile_op,
        VInst.VADDS,
        # dav_c220 AddsIntrinsicsImpl: SupportType<T, half, float, int16_t, int32_t>.
        supported={DType.FP16, DType.FP32, DType.INT16, DType.INT32},
        operand_kind="scalar",
        wrapper_mask=True,
    )


__all__ = ["ascend_c_api_adds"]
