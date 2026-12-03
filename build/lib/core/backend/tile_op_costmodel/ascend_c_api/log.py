# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    lower_continuous_compound_unary,
    lower_continuous_unary,
    lower_mask_unary,
    lower_reg_log,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.entity import DType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.LOG, TileOpType.ASCEND_C_API, version=1,
                 arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_log(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_log` 的职责。"""
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("Log requires exactly one input and one output tensor")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        algo = tile_op.attrs.get("algo", "INTRINSIC")
        if tile_op.attrs.get("overload", "count") not in {None, "count"}:
            if algo != "INTRINSIC":
                raise NotImplementedError(
                    "A5 Log compound precision mode is currently represented for the count overload"
                )
            return lower_mask_unary(
                tile_op, api_name="Log", terminal=VInst.VLN, lowerer=lower_reg_log,
                supported={DType.FP16, DType.FP32},
            )
        if algo == "PRECISION_1ULP_FTZ_FALSE":
            return lower_continuous_compound_unary(
                tile_op,
                api_name="Log",
                terminal=VInst.VLN,
                source_op="LnCompute",
                supported={DType.FP16, DType.FP32},
                config={"algo": algo, "source_mode": "LogSpecificMode"},
            )
        if algo != "INTRINSIC":
            raise NotImplementedError(f"A5 Log algorithm {algo!r} is not supported by dav_c310")
        return lower_continuous_unary(
            tile_op,
            api_name="Log",
            terminal=VInst.VLN,
            lowerer=lower_reg_log,
            supported={DType.FP16, DType.FP32},
        )
    count = tile_op.attrs.get("count", tile_op.attrs.get("cal_count"))
    attrs = {}
    if count is not None:
        attrs["count"] = count
    cce_list = lower_api_child(
        tile_op,
        TileOpCode.LN,
        inputs=tile_op.i_operand,
        outputs=tile_op.o_operand,
        attrs=attrs,
        version=1,
    )
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_log"]
