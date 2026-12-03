# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CceHardEvent, CcePipe
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst

_METADATA_APIS = [
    TileOpCode.ALLOC_TENSOR,
    TileOpCode.FREE_TENSOR,
    TileOpCode.EN_QUE,
    TileOpCode.DE_QUE,
    TileOpCode.INIT_BUFFER,
    TileOpCode.GET_BLOCK_IDX,
    TileOpCode.GET_BLOCK_NUM,
    TileOpCode.GET_SUB_BLOCK_IDX,
    TileOpCode.GET_SUB_BLOCK_NUM,
    TileOpCode.GET_TPIPE_PTR,
    TileOpCode.GET_VALUE,
    TileOpCode.GLOBAL_TENSOR,
    TileOpCode.LOCAL_TENSOR,
    TileOpCode.TBUF,
    TileOpCode.TPIPE,
    TileOpCode.TQUE,
    TileOpCode.ASC_ATOMIC_ADD,
    TileOpCode.ASC_ATOMIC_CAS,
    TileOpCode.ASC_ATOMIC_MAX,
    TileOpCode.ASC_ATOMIC_SUB,
    TileOpCode.MATMUL,
]

_SCALAR_APIS = [
    TileOpCode.BFLOAT162FLOAT,
    TileOpCode.FLOAT2BFLOAT16,
    TileOpCode.FLOAT2HALF,
    TileOpCode.HALF2FLOAT,
    TileOpCode.FABS_F,
    TileOpCode.FMA_F,
    TileOpCode.ISNAN,
    TileOpCode.RINT_F,
    TileOpCode.SQRT_F,
]


@tile_op_handler(_METADATA_APIS, TileOpType.ASCEND_C_API)
def ascend_c_api_metadata(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_metadata` 的职责。"""
    return TileOpLatency(
        latency=0,
        cycles=0,
        unit_latency={},
        cce_list=[],
        metadata={"state": tile_op.opcode.value, "source_api_kind": "metadata"},
    )


@tile_op_handler(_SCALAR_APIS, TileOpType.ASCEND_C_API)
def ascend_c_api_scalar_helper(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_scalar_helper` 的职责。"""
    return TileOpLatency(
        latency=0,
        cycles=0,
        unit_latency={},
        cce_list=[],
        metadata={"state": tile_op.opcode.value, "source_api_kind": "scalar_helper"},
    )


@tile_op_handler(TileOpCode.ASC_SYNCTHREADS, TileOpType.ASCEND_C_API)
def ascend_c_api_asc_syncthreads(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_asc_syncthreads` 的职责。"""
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    if arch is not ArchFamily.A5:
        return TileOpLatency(
            latency=0,
            cycles=0,
            unit_latency={},
            cce_list=[],
            metadata={
                "state": tile_op.opcode.value,
                "source_api_kind": "metadata",
                "source_gap": "asc_syncthreads source leaf is arch35-only in api_impl_library",
            },
        )
    return evaluate_cce_latency(tile_op, [CceInst(VInst.ASC_SYNCTHREADS)])


@tile_op_handler(TileOpCode.ASC_VF_CALL, TileOpType.ASCEND_C_API)
def ascend_c_api_vf_call(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_vf_call` 的职责。"""
    result = evaluate_cce_latency(tile_op, [CceInst(
        VInst.ASC_VF_CALL,
        args={"thread_nums": tile_op.attrs.get("thread_nums")},
    )])
    result.metadata["source_api_kind"] = "vf_call"
    return result


@tile_op_handler(TileOpCode.CROSS_CORE_BARRIER, TileOpType.ASCEND_C_API)
def ascend_c_api_cross_core_barrier(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_cross_core_barrier` 的职责。"""
    pipe = CcePipe.from_value(tile_op.attrs.get("pipe", CcePipe.PIPE_ALL))
    cce_list = []
    if pipe is not CcePipe.PIPE_V:
        cce_list.append(CceInst(VInst.PIPE_BARRIER, args={"cce_args": [pipe.value]}))
    return evaluate_cce_latency(tile_op, cce_list)


def _cross_core_flag(tile_op: TileOpEntity, inst: VInst) -> TileOpLatency:
    """处理 `_cross_core_flag` 的职责。"""
    event = tile_op.attrs.get("event", CceHardEvent.MTE1_M)
    event = CceHardEvent(event) if not isinstance(event, CceHardEvent) else event
    if event not in {CceHardEvent.MTE1_M, CceHardEvent.M_MTE1, CceHardEvent.M_FIX, CceHardEvent.FIX_M}:
        raise NotImplementedError(f"{tile_op.opcode.value} does not support HardEvent::{event.value}")
    default_mem = "L0C" if event in {CceHardEvent.M_FIX, CceHardEvent.FIX_M} else "L0A"
    return evaluate_cce_latency(tile_op, [CceInst(inst, args={
        "event": event.value,
        "event_id": int(tile_op.attrs.get("event_id", 0)),
        "mem": tile_op.attrs.get("mem", default_mem),
        "is_virtual": bool(tile_op.attrs.get("is_virtual", False)),
    })])


@tile_op_handler(TileOpCode.CROSS_CORE_SET_FLAG, TileOpType.ASCEND_C_API)
def ascend_c_api_cross_core_set_flag(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_cross_core_set_flag` 的职责。"""
    return _cross_core_flag(tile_op, VInst.HSET_FLAG)


@tile_op_handler(TileOpCode.CROSS_CORE_WAIT_FLAG, TileOpType.ASCEND_C_API)
def ascend_c_api_cross_core_wait_flag(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_cross_core_wait_flag` 的职责。"""
    return _cross_core_flag(tile_op, VInst.HWAIT_FLAG)


__all__ = [
    "ascend_c_api_metadata",
    "ascend_c_api_scalar_helper",
    "ascend_c_api_asc_syncthreads",
    "ascend_c_api_vf_call",
    "ascend_c_api_cross_core_barrier",
    "ascend_c_api_cross_core_set_flag",
    "ascend_c_api_cross_core_wait_flag",
]
