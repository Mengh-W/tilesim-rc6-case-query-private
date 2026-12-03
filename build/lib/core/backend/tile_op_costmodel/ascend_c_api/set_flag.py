# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import CoreType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CceHardEvent, CcePipe, VInst


@tile_op_handler(opcode=TileOpCode.SET_FLAG, op_type=TileOpType.ASCEND_C_API)
def ascend_c_api_set_flag(tile_op: TileOpEntity) -> TileOpLatency:
    # Sources:
    # - source_api/basic_core/SetFlag.generic.hpp: SetFlagImpl/SetFlagInternal.
    # - source_api/basic_core/SetFlag.dav_c220.hpp and .dav_c310.hpp:
    #   direct SetFlag(srcPipe, dstPipe, eventID) overload.
    """处理 `ascend_c_api_set_flag` 的职责。"""
    event_id = _event_id(tile_op)
    direct_pipes = _direct_pipes(tile_op)
    if direct_pipes is not None:
        return _flag_latency(tile_op, VInst.SET_FLAG, *direct_pipes, event_id)

    event = CceHardEvent.from_value(tile_op.attrs["event"])
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    core_type = tile_op.attrs.get("core_type", CoreType.AIV)
    if isinstance(core_type, str):
        core_type = CoreType[core_type.upper()]
    if core_type not in {CoreType.AIC, CoreType.AIV}:
        raise ValueError("SetFlag core_type must be AIC or AIV")

    if event is CceHardEvent.MAX:
        return _empty_latency(tile_op)
    if event is CceHardEvent.V_V:
        if arch is ArchFamily.A5 and core_type is CoreType.AIC:
            return _empty_latency(tile_op)
        return _barrier_latency(tile_op, CcePipe.PIPE_V)
    if event is CceHardEvent.FIX_FIX:
        if arch is ArchFamily.A5 and core_type is not CoreType.AIC:
            return _empty_latency(tile_op)
        return _barrier_latency(tile_op, CcePipe.PIPE_FIX)
    if event is CceHardEvent.FIX_V:
        raise NotImplementedError("HardEvent::FIX_V is only enabled for __NPU_ARCH__ 5102")
    if arch is ArchFamily.A5:
        src, dst = event.pipes
        enabled_pipes = _A5_VECTOR_PIPES if core_type is CoreType.AIV else _A5_CUBE_PIPES
        if src not in enabled_pipes or dst not in enabled_pipes:
            return _empty_latency(tile_op)
        return _flag_latency(tile_op, VInst.SET_FLAG, src, dst, event_id)

    return _flag_latency(tile_op, VInst.SET_FLAG, *event.pipes, event_id)


def _event_id(tile_op: TileOpEntity) -> int:
    """处理 `_event_id` 的职责。"""
    event_id = tile_op.attrs.get("event_id")
    if not isinstance(event_id, int) or isinstance(event_id, bool) or event_id < 0:
        raise ValueError("SetFlag event_id must be a non-negative integer")
    return event_id


def _direct_pipes(tile_op: TileOpEntity) -> tuple[CcePipe, CcePipe] | None:
    """处理 `_direct_pipes` 的职责。"""
    if "src_pipe" not in tile_op.attrs and "dst_pipe" not in tile_op.attrs:
        return None
    if "src_pipe" not in tile_op.attrs or "dst_pipe" not in tile_op.attrs:
        raise ValueError("SetFlag direct overload requires both src_pipe and dst_pipe")
    return CcePipe.from_value(tile_op.attrs["src_pipe"]), CcePipe.from_value(tile_op.attrs["dst_pipe"])


def _flag_latency(
    tile_op: TileOpEntity,
    inst: VInst,
    src: CcePipe,
    dst: CcePipe,
    event_id: int,
) -> TileOpLatency:
    """处理 `_flag_latency` 的职责。"""
    return evaluate_cce_latency(
        tile_op,
        [CceInst(inst, args={"cce_args": [src.value, dst.value, event_id]})],
    )


def _barrier_latency(tile_op: TileOpEntity, pipe: CcePipe) -> TileOpLatency:
    """处理 `_barrier_latency` 的职责。"""
    return evaluate_cce_latency(
        tile_op,
        [CceInst(VInst.PIPE_BARRIER, args={"cce_args": [pipe.value]})],
    )


def _empty_latency(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `_empty_latency` 的职责。"""
    return evaluate_cce_latency(tile_op, [])


# kernel_event.h IsSplitVectorPipe/IsSplitCubePipe for __NPU_ARCH__ == 3510.
_A5_VECTOR_PIPES = {
    CcePipe.PIPE_S, CcePipe.PIPE_V, CcePipe.PIPE_MTE2, CcePipe.PIPE_MTE3,
}
_A5_CUBE_PIPES = {
    CcePipe.PIPE_S, CcePipe.PIPE_MTE1, CcePipe.PIPE_MTE2,
    CcePipe.PIPE_FIX, CcePipe.PIPE_M,
}


__all__ = ["ascend_c_api_set_flag"]
