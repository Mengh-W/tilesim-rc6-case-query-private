# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.SET_FMATRIX, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_set_fmatrix(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_set_fmatrix` 的职责。"""
    mode = str(tile_op.attrs.get("mode", "RIGHT")).upper()
    if mode not in {"RIGHT", "FMATRIX_RIGHT", "LEFT", "FMATRIX_LEFT"}:
        raise ValueError("SetFmatrix mode must be LEFT or RIGHT")
    # dav_c220/kernel_operator_mm_impl.h:424-461 supplies both register writes.
    inst = VInst.SET_FMATRIX if mode in {"LEFT", "FMATRIX_LEFT"} else VInst.SET_FMATRIX_B
    config = tile_op.attrs.get("config")
    if config is None:
        l1_h = tile_op.attrs.get("l1_h")
        l1_w = tile_op.attrs.get("l1_w")
        pad_list = tile_op.attrs.get("pad_list")
        if not isinstance(l1_h, int) or not isinstance(l1_w, int):
            raise ValueError("SetFmatrix requires l1_h/l1_w or config")
        if not isinstance(pad_list, (list, tuple)) or len(pad_list) != 4:
            raise ValueError("SetFmatrix pad_list must contain four values")
    result = evaluate_cce_latency(tile_op, [CceInst(inst, args=dict(tile_op.attrs))])
    result.metadata["model_status"] = "structural_control"
    return result


__all__ = ["ascend_c_api_set_fmatrix"]
