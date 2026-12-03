# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe, VInst


@tile_op_handler(opcode=TileOpCode.PIPE_BARRIER, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_pipe_barrier(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_pipe_barrier` 的职责。"""
    pipe = CcePipe.from_value(tile_op.attrs["pipe"])
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    core_type = tile_op.attrs.get("core_type", CoreType.AIV)

    cce_list = []

    # Source: CANN 9.0 kernel_reg.h PipeBarrierImpl, __NPU_ARCH__ == 2201.
    # PIPE_V is suppressed only on an AIC.  The AIV path used by Ascend C
    # vector APIs executes pipe_barrier(PIPE_V); dropping it used to make
    # every multi-stage activation much too cheap.
    if arch is ArchFamily.A2_A3:
        if not (core_type is CoreType.AIC and pipe is CcePipe.PIPE_V):
            cce_list.append(CceInst(VInst.PIPE_BARRIER, args={"cce_args": [pipe.value]}))

    # Source: kernel_reg.h PipeBarrierImpl, lines 90-113.
    # A5/dav_c310 (__NPU_ARCH__ 3510) calls pipe_barrier for PIPE_V on AIV.
    elif arch is ArchFamily.A5:
        cce_list.append(CceInst(VInst.PIPE_BARRIER, args={"cce_args": [pipe.value]}))
    else:
        raise NotImplementedError(f"unsupported PipeBarrier arch: {arch}")

    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_pipe_barrier"]
