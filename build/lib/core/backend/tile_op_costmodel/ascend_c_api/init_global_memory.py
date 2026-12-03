# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from ._child_api import lower_api_child
from core.common.cce_vinst import CcePipe
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.arch.names import ArchFamily
from core.common.entity import CoreType, DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


@tile_op_handler(TileOpCode.INIT_GLOBAL_MEMORY, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_init_global_memory(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_init_global_memory` 的职责。"""
    if not tile_op.o_operand:
        raise ValueError("InitGlobalMemory requires one GM dst output")
    dst = tile_op.o_operand[0]
    if dst.buffer_type is not MemLoc.GM:
        raise ValueError("InitGlobalMemory dst must be in GM")
    dtype = dst.data_type_str
    if not isinstance(dtype, DType):
        raise TypeError("InitGlobalMemory dst dtype must be DType")

    count = tile_op.attrs.get("count")
    if count is None:
        shape = list(dst.shape) if dst.shape else []
        if len(shape) != 1:
            raise ValueError("InitGlobalMemory requires attrs['count'] or a 1-D dst shape")
        count = int(shape[0])
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("InitGlobalMemory count must be a non-negative int")
    value = tile_op.attrs.get("value")
    if value is None:
        raise ValueError("InitGlobalMemory requires attrs['value']")

    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_init(tile_op, dst, count, value)

    bytes_total = count * dtype.size
    cce_list = [
        CceInst(
            VInst.INIT_GLOBAL_MEMORY,
            dtype=dtype,
            repeat=1,
            args={
                "scalar": value,
                "bytes": bytes_total,
                "src_mem": MemLoc.UB,
                "dst_mem": MemLoc.GM,
                "core_type": CoreType.AIV,
                "core_count": tile_op.context.core_num,
            },
        )
    ]
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = ["ascend_c_api_init_global_memory"]


def _lower_a5_init(tile_op, dst, count, value):
    """init_global_memory_v310_impl.h; PopStackBuffer capacity is contextual.

    The standalone calibration kernel has no preceding TPipe allocations, so
    the default reaches the SDK's 255-vector cap. Callers with live allocations
    must supply the remaining stack capacity in available_ub_bytes.
    """
    maximum = 255 * 256
    available = tile_op.attrs.get("available_ub_bytes", maximum)
    if type(available) is not int or available < 32 or available % 32:
        raise ValueError("InitGlobalMemory available_ub_bytes must be positive and 32-byte aligned")
    pop_count = min(available, maximum) // dst.data_type_str.size
    pop = TileEntity(f"{tile_op.magic}:pop_stack", dst.data_type_str, MemLoc.UB, [pop_count])
    cce = lower_api_child(tile_op, TileOpCode.DUPLICATE, inputs=[], outputs=[pop],
                          attrs={"count": pop_count, "scalar": value}, version=1)
    event = {"src_pipe": CcePipe.PIPE_V, "dst_pipe": CcePipe.PIPE_MTE3, "event_id": 0}
    for opcode in (TileOpCode.SET_FLAG, TileOpCode.WAIT_FLAG):
        cce += lower_api_child(tile_op, opcode, inputs=[], outputs=[], attrs=event)
    offset = 0
    while offset < count:
        elements = min(pop_count, count-offset)
        copies = lower_api_child(tile_op, TileOpCode.DATA_COPY_PAD, inputs=[pop], outputs=[dst],
            attrs={"overload":"ext_params", "block_count":1, "block_len":elements*dst.data_type_str.size,
                   "src_stride":0, "dst_stride":0}, version=1)
        for inst in copies:
            inst.args.update(src_offset_bytes=0, dst_offset_bytes=offset*dst.data_type_str.size)
        cce += copies
        offset += elements
    cce += lower_api_child(tile_op, TileOpCode.PIPE_BARRIER, inputs=[], outputs=[], attrs={"pipe":CcePipe.PIPE_MTE3})
    result = evaluate_cce_latency(tile_op,cce)
    result.metadata.update(source_impl="InitGlobalMemoryImpl/dav_3510", pop_elements=pop_count,
                           available_ub_bytes=available, ub_capacity_scope="standalone default or explicit remaining capacity")
    return result
