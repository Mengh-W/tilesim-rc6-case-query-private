# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SET_LOAD_DATA_REPEAT, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_set_load_data_repeat(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_load_data_repeat` 的职责。"""
    if tile_op.i_operand or tile_op.o_operand:
        raise ValueError("SetLoadDataRepeat must not have tensor operands")
    a5 = tile_op.context.arc_config.arch_family is ArchFamily.A5
    values = {name: tile_op.attrs.get(name, 0) if a5 and name == "dst_stride" else tile_op.attrs.get(name) for name in
              ("repeat_stride", "repeat_time", "repeat_mode", "dst_stride")}
    for name, value in values.items():
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"SetLoadDataRepeat {name} must be a non-negative int")
    if values["repeat_mode"] not in {0, 1}:
        raise ValueError("SetLoadDataRepeat repeat_mode must be 0 or 1")
    if values["repeat_stride"] > 0xFFFF or values["repeat_time"] > 0xFF:
        raise ValueError("SetLoadDataRepeat repeat_stride/repeat_time exceed the CCE config bit fields")
    config = (values["repeat_stride"] | (values["repeat_time"] << 16) |
              (values["repeat_mode"] << 24))
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        # dav_c310 SetLoadDataRepeatCal only writes Internal::g_rptConfig;
        # it does not issue set_l3d_rpt or any other CCE instruction.
        result = evaluate_cce_latency(tile_op, [])
        result.metadata.update({
            "source_impl": "SetLoadDataRepeatCal",
            "state": "Internal::g_rptConfig",
            "rpt_config": config,
        })
        return result
    return evaluate_cce_latency(tile_op, [
        CceInst(VInst.SET_L3D_RPT, args={"cce_args": [config], **values})
    ])


__all__ = ["ascend_c_api_set_load_data_repeat"]
