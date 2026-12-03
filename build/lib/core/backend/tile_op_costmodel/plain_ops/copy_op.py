# Copyright (c) Huawei Technologies Co., Ltd. 2025-2025. All rights reserved.
import math
from dataclasses import replace

from core.arch.performance import BandwidthRequest, VectorRequest
from core.backend.tile_op_costmodel.copy_timing import predict_copy_timing
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.backend.tile_op_costmodel.plain_ops.vec_overhead import tile_overhead_cycles
from core.common.entity import CoreType, CoreUnit, MemLoc, VecOpType, CycleType
from core.common.log_format import logging
from core.common.tile_op_enum import TileOpCode, TileOpType

logger = logging.getLogger(__name__)


def _copy_request(src_tile, dst_tile, core_count: int, instruction: str | None = None) -> BandwidthRequest:
    # A global index may be represented as a scalar region while the allocated
    # local tile carries the transfer extent. Only apply that explicit case;
    # other shape mismatches retain the destination-side legacy semantics.
    shared_mem = {MemLoc.GM, MemLoc.L2, MemLoc.SHM}
    if src_tile.buffer_type in shared_mem and math.prod(src_tile.shape) == 1:
        extent_tile = dst_tile
    elif dst_tile.buffer_type in shared_mem and math.prod(dst_tile.shape) == 1:
        extent_tile = src_tile
    else:
        extent_tile = dst_tile
    shape = extent_tile.shape
    burst = math.prod(shape[:-1]) if len(shape) > 1 else 1
    burst_len = shape[-1] * extent_tile.data_type_str.size if shape else extent_tile.data_type_str.size
    core_type = CoreType.AIV if src_tile.buffer_type == MemLoc.UB or dst_tile.buffer_type == MemLoc.UB else CoreType.AIC
    return BandwidthRequest(
        burst=burst,
        burst_len=burst_len,
        src_mem=src_tile.buffer_type,
        dst_mem=dst_tile.buffer_type,
        core_type=core_type,
        core_count=max(core_count, 1),
        instruction=instruction,
    )


@tile_op_handler(opcode=TileOpCode.COPY, op_type=TileOpType.PLAIN)
def plain_copy(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise Exception("copy should have one input and one output")

    src_tile = tile_op.i_operand[0]
    dst_tile = tile_op.o_operand[0]

    src_mem = src_tile.buffer_type
    dst_mem = dst_tile.buffer_type
    context = tile_op.context
    # A masked tail can have an empty logical extent. It issues no DMA payload.
    if any(dim == 0 for tile in (src_tile, dst_tile) for dim in tile.shape):
        unit = TileOpCode.COPY.get_core_units(src_mem, dst_mem)[0]
        return TileOpLatency(latency=0.0, cycles=0, unit_latency={unit: 0.0},
                             data_transfer={(src_mem, dst_mem): 0})

    data_transfer = {}
    small_pkt_transfer = {}

    if context.arc_config.performance.supports_bandwidth(src_mem, dst_mem):
        request = _copy_request(src_tile, dst_tile, context.core_num,
                                (tile_op.attrs or {}).get("bandwidth_instruction"))
        if context.l2_probabilities:
            if len(context.l2_probabilities) != 1:
                raise ValueError("COPY expects one L2 transfer probability")
            request = replace(request, l2_hit_probability=context.l2_probabilities[0])
        timing = predict_copy_timing(context.arc_config, request)
        request = timing.request
        latency = timing.latency
        cycles = timing.cycles
        data_size = timing.bytes_per_core
        data_transfer = {(src_mem, dst_mem): data_size}
        if timing.small_packet["is_small_packet"]:
            small_pkt_transfer = {(src_mem, dst_mem): data_size}
    elif src_mem == MemLoc.UB and dst_mem == MemLoc.UB:
        # VCOPY指令
        arc_config = context.arc_config
        vec_inst = VecOpType.from_str('VCOPY')

        input_d_type = src_tile.data_type_str
        repeats = math.ceil(
            math.prod(dst_tile.shape) * input_d_type.size / arc_config.vec_config.vec_size_single_repeat[input_d_type])
        cycles = arc_config.performance.predict_vector(
            VectorRequest(vec_inst, input_d_type, CycleType.COMPUTING_CYCLES, repeat=repeats)
        ).cycles

        cycles += tile_overhead_cycles(tile_op, vec_inst, input_d_type)

        latency = cycles / arc_config.aiv_clock_freq
    else:
        raise KeyError(
            f"Architecture {context.arc_config.spec_name} has no performance model for "
            f"copy path {src_mem.value}->{dst_mem.value}"
        )
    core_unit = TileOpCode.COPY.get_core_units(src_mem, dst_mem)[0]

    metadata = {}
    if context.arc_config.performance.supports_bandwidth(src_mem, dst_mem):
        metadata["small_packet_transfers"] = [timing.small_packet]
    if context.collect_l2_transfers and context.arc_config.performance.supports_bandwidth(src_mem, dst_mem):
        metadata["transfer_instructions"] = [{
            "instruction": "plain_copy", "src_mem": src_mem.value, "dst_mem": dst_mem.value,
            "bytes": data_size, "blockCount": request.burst, "blockLenBytes": request.burst_len,
            "core_count": request.core_count, "bandwidth_instruction": request.instruction,
            "src_stride": request.src_stride, "dst_stride": request.dst_stride,
            "l2_hit_probability": request.l2_hit_probability,
        }]
    return TileOpLatency(latency=latency, unit_latency={core_unit: latency}, data_transfer=data_transfer, cycles=cycles, small_pkt_transfer=small_pkt_transfer, metadata=metadata)


@tile_op_handler(opcode=TileOpCode.FIXPIPE, op_type=TileOpType.PLAIN)
def plain_fixpipe(tile_op: TileOpEntity) -> TileOpLatency:
    """Model HiVM L0C writeback on the physical FixPipe component.

    Use an exact architecture bandwidth path when it exists (notably
    L0C->UB).  950PR does not currently expose a standalone L0C->GM sweep, so
    GM writeback uses its fitted UB->GM path for the same payload as a
    documented proxy.  Both paths retain the physical ``AIC_FIXPIPE`` resource
    and L0C-origin data-volume accounting.  This is more faithful than the
    former COPY fallback, which either failed lookup or charged the operation
    to AIV_MTE3.
    """
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise Exception("fixpipe should have one input and one output")
    src_tile = tile_op.i_operand[0]
    dst_tile = tile_op.o_operand[0]
    if src_tile.buffer_type != MemLoc.L0C:
        raise ValueError(f"fixpipe source must be L0C, got {src_tile.buffer_type.value}")
    performance = tile_op.context.arc_config.performance
    exact_path = performance.supports_bandwidth(MemLoc.L0C, dst_tile.buffer_type)
    if not exact_path and dst_tile.buffer_type != MemLoc.GM:
        raise KeyError(
            f"Architecture {tile_op.context.arc_config.spec_name} has no plain "
            f"FixPipe proxy for L0C->{dst_tile.buffer_type.value}"
        )

    shape = dst_tile.shape
    burst = math.prod(shape[:-1]) if len(shape) > 1 else 1
    burst_len = (
        shape[-1] * dst_tile.data_type_str.size
        if shape else dst_tile.data_type_str.size
    )
    # L0C->UB is a private per-core path.  GM writeback is shared and uses the
    # launch occupancy to select the aggregate fitted bandwidth curve.
    core_count = max(tile_op.context.core_num, 1)
    request_src = MemLoc.L0C if exact_path else MemLoc.UB
    timing = predict_copy_timing(
        tile_op.context.arc_config, BandwidthRequest(
            burst=burst,
            burst_len=burst_len,
            src_mem=request_src,
            dst_mem=dst_tile.buffer_type,
            core_type=CoreType.AIC,
            core_count=core_count,
        )
    )
    core_count = timing.request.core_count
    latency = timing.latency
    cycles = timing.cycles
    data_size = timing.bytes_per_core
    metadata = {
        "bandwidth_proxy": None if exact_path else "UB->GM",
        "physical_path": f"L0C->{dst_tile.buffer_type.value}",
        "small_packet_transfers": [dict(timing.small_packet, src_mem=MemLoc.L0C.value)],
    }
    if tile_op.context.collect_l2_transfers and dst_tile.buffer_type == MemLoc.GM:
        metadata["transfer_instructions"] = [{
            "instruction": "plain_fixpipe", "src_mem": MemLoc.L0C.value,
            "dst_mem": MemLoc.GM.value, "bytes": data_size,
            "blockCount": burst, "blockLenBytes": burst_len, "core_count": core_count,
        }]
    return TileOpLatency(
        latency=latency,
        unit_latency={CoreUnit.AIC_FIXPIPE: latency},
        data_transfer={(MemLoc.L0C, dst_tile.buffer_type): data_size},
        cycles=cycles,
        small_pkt_transfer={(MemLoc.L0C, dst_tile.buffer_type): data_size}
            if timing.small_packet["is_small_packet"] else {},
        metadata=metadata,
    )
