# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Ascend C ``Sort`` lowering for dav_c220 and dav_c310."""

import math

from core.arch.names import ArchFamily
from ._packed_sort import lower_packed_sort
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    build_structured_cce_inst,
    lower_reg_load_align,
    lower_source_instruction,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    tensor_value,
)
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe, VInst
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _cal_count(tile_op: TileOpEntity, tensor: TileEntity) -> int:
    value = tile_op.attrs.get("cal_count", tile_op.attrs.get("count"))
    if value is None:
        value = int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError("Sort count must be a positive int")
    return value


def _temp_tensor(tile_op: TileOpEntity, name: str, like: TileEntity) -> TileEntity:
    return TileEntity(
        f"{tile_op.magic}:{name}", like.data_type_str, MemLoc.UB, list(like.shape)
    )


@tile_op_handler(
    TileOpCode.SORT,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=ArchFamily.A5,
)
def ascend_c_api_sort(tile_op: TileOpEntity) -> TileOpLatency:
    if tile_op.attrs.get("packed_pairs"):
        return lower_packed_sort(tile_op)
    builder = VfSegmentBuilder()
    if len(tile_op.i_operand) < 2 or len(tile_op.o_operand) < 2:
        raise ValueError("Sort requires value/index inputs and value/index outputs")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_sort(tile_op, builder=builder)
    return _lower_a2_sort(tile_op)


def _lower_a2_sort(tile_op: TileOpEntity) -> TileOpLatency:
    src, src_index = tile_op.i_operand[:2]
    dst, dst_index = tile_op.o_operand[:2]
    count = _cal_count(tile_op, src)
    repeat = max(1, math.ceil(count / 32))
    is_full_sort = bool(tile_op.attrs.get("is_full_sort", False))
    cce_list = lower_api_child(
        tile_op,
        TileOpCode.SORT32,
        inputs=[src, src_index],
        outputs=[dst],
        attrs={"repeat_time": min(repeat, 255)},
    )
    if not is_full_sort:
        return evaluate_cce_latency(tile_op, cce_list)
    sorted_values = _temp_tensor(tile_op, "sorted_values", dst)
    cce_list.extend(lower_api_child(
        tile_op,
        TileOpCode.MRGSORT,
        inputs=[dst, dst, dst, dst],
        outputs=[sorted_values],
        attrs={
            "element_lengths": [min(32, count)] * 4,
            "valid_bit": 0b1111,
            "repeat_time": min(repeat, 255),
            "if_exhausted_suspension": False,
        },
    ))
    cce_list.extend(lower_api_child(
        tile_op,
        TileOpCode.EXTRACT,
        inputs=[sorted_values],
        outputs=[dst, dst_index],
        attrs={"repeat_time": min(repeat, 255)},
    ))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_sort(tile_op: TileOpEntity, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    src, src_index = tile_op.i_operand[:2]
    dst, dst_index = tile_op.o_operand[:2]
    workspace = tile_op.i_operand[2] if len(tile_op.i_operand) > 2 else TileEntity(
        f"{tile_op.magic}:stack_buffer", DType.UINT8, MemLoc.UB, [1]
    )
    require_ub_operands([src, src_index, workspace, dst, dst_index], "Sort")
    if src.data_type_str is not dst.data_type_str:
        raise ValueError("A5 Sort value dtypes must match")
    if src_index.data_type_str is not dst_index.data_type_str:
        raise ValueError("A5 Sort index dtypes must match")
    count = _cal_count(tile_op, src)
    sort_type = tile_op.attrs.get("sort_type", "RADIX_SORT")
    if sort_type == "MERGE_SORT":
        return _lower_a5_merge_sort(
            tile_op, src, src_index, workspace, dst, dst_index, count
        ,    builder=builder,
        )
    if sort_type != "RADIX_SORT":
        raise NotImplementedError(f"A5 Sort type {sort_type!r} is not modeled")

    dtype = src.data_type_str
    if dtype is DType.FP32 and src_index.data_type_str is DType.INT32:
        from ._radix_vf import lower_sort_fp32
        return lower_sort_fp32(tile_op, src, src_index, workspace, dst, dst_index, count, builder=builder)
    if dtype not in {DType.INT8, DType.UINT8, DType.INT16, DType.FP16, DType.BF16,
                     DType.INT32, DType.FP32, DType.INT64, DType.UINT64}:
        raise NotImplementedError(f"A5 radix Sort is not modeled for {dtype.name}")
    repeat_stride, repeat = repeat_geometry(tile_op, count, DType.FP32)
    src_mem, src_index_mem = tensor_value(src, builder=builder), tensor_value(src_index, builder=builder)
    dst_mem, dst_index_mem = tensor_value(dst, builder=builder), tensor_value(dst_index, builder=builder)
    workspace_mem = tensor_value(workspace, builder=builder)
    rounds = dtype.size
    cce_list: list[CceInst] = []
    current_values, current_indices = src_mem, src_index_mem
    for round_index in range(rounds):
        histogram = tensor_value(TileEntity(
            f"{tile_op.magic}:exclusive_sum_{round_index}", DType.INT16, MemLoc.UB, [256]
        ), builder=builder)
        byte_keys = tensor_value(TileEntity(
            f"{tile_op.magic}:byte_keys_{round_index}", DType.UINT8, MemLoc.UB, [count]
        ), builder=builder)
        local_index = tensor_value(TileEntity(
            f"{tile_op.magic}:local_index_{round_index}", DType.INT32, MemLoc.UB, [count]
        ), builder=builder)
        next_values = dst_mem if round_index == rounds - 1 else tensor_value(TileEntity(
            f"{tile_op.magic}:values_{round_index}", dtype, MemLoc.UB, [count]
        ), builder=builder)
        next_indices = dst_index_mem if round_index == rounds - 1 else tensor_value(TileEntity(
            f"{tile_op.magic}:indices_{round_index}", DType.INT32, MemLoc.UB, [count]
        ), builder=builder)
        cce_list.extend([
            _source_vf(tile_op, "GetExclusiveSum", dtype, count, repeat, repeat_stride,
                       [current_values, workspace_mem], [histogram, byte_keys], round_index, builder=builder),
            _source_vf(tile_op, "EightBitsSort", dtype, count, repeat, repeat_stride,
                       [byte_keys, histogram], [local_index], round_index, builder=builder),
            _source_vf(tile_op, "LocalSort", dtype, count, repeat, repeat_stride,
                       [byte_keys, histogram, local_index], [local_index], round_index, builder=builder),
            _source_vf(
                tile_op,
                "UpdateValueByLocalIndex" if round_index == 0 else "UpdateValueAndIndexByLocalIndex",
                dtype,
                count,
                repeat,
                repeat_stride,
                [current_values, current_indices, local_index],
                [next_values, next_indices],
                round_index,
                builder=builder,
            ),
        ])
        current_values, current_indices = next_values, next_indices
    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "source_impl": "SortImpl/RADIX_SORT",
        "radix_rounds": rounds,
        "source_gap": "Reg::Gather/Scatter source leaves are structural placeholders",
    })
    return result


def _source_vf(
    tile_op: TileOpEntity,
    source_impl: str,
    dtype: DType,
    count: int,
    repeat: int,
    repeat_stride: int,
    inputs,
    outputs,
    round_index: int,
    *,
    builder=None,
) -> CceInst:
    if builder is None:
        builder = VfSegmentBuilder()
    loaded = [reg_value(DType[value.dtype.upper()], f'{source_impl}_src_{index}', builder=builder)
              for index, value in enumerate(inputs)]
    body = [
        *(lower_reg_load_align(dst_reg, src_mem) for dst_reg, src_mem in zip(loaded, inputs)),
        lower_source_instruction(
        "Sort",
        source_impl,
        src=loaded,
        dst=list(outputs),
        reason="source_vf_uses_gather_scatter_or_ar_state_not_supported_by_vfsimulator",
        config={"radix_round": round_index},
        ),
    ]
    return build_structured_cce_inst(
        api_name="Sort",
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={"arch": "dav_c310", "radix_round": round_index},
        builder=builder,
    )


def _lower_a5_merge_sort(
    tile_op: TileOpEntity,
    src: TileEntity,
    src_index: TileEntity,
    workspace: TileEntity,
    dst: TileEntity,
    dst_index: TileEntity,
    count: int,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower the dav_c310 ``SortImpl<MERGE_SORT>`` and ``DoFullSort`` chain."""

    if builder is None:
        builder = VfSegmentBuilder()
    if src.data_type_str not in {DType.FP16, DType.FP32} or count % 32:
        raise NotImplementedError("A5 MERGE_SORT requires FP16/FP32 and count aligned to 32")
    if len(tile_op.i_operand) < 3:
        raise ValueError("A5 MERGE_SORT requires the shared temporary workspace input")

    dtype = src.data_type_str
    repeat = count // 32
    proposal_elements = count * 8 // dtype.size
    src_elements = math.prod(src.shape) if src.shape else 1
    dst_elements = math.prod(dst.shape) if dst.shape else 1
    workspace_bytes = (
        (math.prod(workspace.shape) if workspace.shape else 1)
        * workspace.data_type_str.size
    )
    if src_elements < count:
        raise ValueError("A5 MERGE_SORT count must not exceed src capacity")
    if dst_elements * dtype.size < count * 8:
        raise ValueError("A5 MERGE_SORT dst capacity must be at least count * 8 bytes")
    if workspace_bytes < count * 8:
        raise ValueError("A5 MERGE_SORT workspace capacity must be at least count * 8 bytes")

    tmp = TileEntity(
        workspace.magic,
        dtype,
        MemLoc.UB,
        [workspace_bytes // dtype.size],
        start_addr=workspace.start_addr,
    )
    cce_list: list[CceInst] = []
    if not bool(tile_op.attrs.get("is_descend", False)):
        repeat_stride, vf_repeat = repeat_geometry(tile_op, count, dtype)
        cce_list.append(
            _source_vf(
                tile_op,
                "DescendProcess",
                dtype,
                count,
                vf_repeat,
                repeat_stride,
                [tensor_value(src, builder=builder)],
                [tensor_value(src, builder=builder)],
                0,
                builder=builder,
            )
        )

    cce_list.extend(lower_api_child(
        tile_op, TileOpCode.SORT32, inputs=[src, src_index], outputs=[dst],
        attrs={"repeat_time": repeat},
    ))

    # DoFullSort first snapshots the 8-field proposals, then repeatedly merges
    # four queues and snapshots the result for the next level.
    cce_list.extend(_data_copy(tile_op, dst, tmp, proposal_elements))
    cce_list.extend(_pipe_v(tile_op))

    single_merge_count = 32
    total_queues = repeat
    tail_queues = total_queues % 4
    full_queues = total_queues - tail_queues
    merge_repeats = full_queues // 4
    while total_queues > 1:
        if merge_repeats:
            cce_list.extend(_merge_sort(
                tile_op,
                tmp,
                dst,
                [single_merge_count] * 4,
                0b1111,
                merge_repeats,
            ))
        cce_list.extend(_pipe_v(tile_op))

        element_count_tail = count % single_merge_count or single_merge_count
        if tail_queues > 1:
            tail_lengths = [single_merge_count] * tail_queues
            tail_lengths[-1] = element_count_tail
            tail_lengths.extend([0] * (4 - tail_queues))
            cce_list.extend(_merge_sort(
                tile_op,
                tmp,
                dst,
                tail_lengths,
                (1 << tail_queues) - 1,
                1,
            ))
        elif tail_queues == 1:
            # FullSortInnerLoopTail expresses this count in 32-byte DataCopy
            # blocks: four blocks per half proposal queue, two per float queue.
            tail_copy_elements = element_count_tail * (4 if dtype is DType.FP16 else 2)
            cce_list.extend(_data_copy(tile_op, tmp, dst, tail_copy_elements))
        cce_list.extend(_pipe_v(tile_op))

        cce_list.extend(_data_copy(tile_op, dst, tmp, proposal_elements))
        cce_list.extend(_pipe_v(tile_op))

        single_merge_count *= 4
        total_queues = math.ceil(total_queues / 4)
        tail_queues = total_queues % 4
        if tail_queues == 0 and element_count_tail != single_merge_count:
            tail_queues = 4
        full_queues = total_queues - tail_queues
        merge_repeats = full_queues // 4

    cce_list.extend(lower_api_child(
        tile_op, TileOpCode.EXTRACT, inputs=[dst], outputs=[dst, dst_index],
        attrs={"repeat_time": repeat},
    ))
    if not bool(tile_op.attrs.get("is_descend", False)):
        repeat_stride, vf_repeat = repeat_geometry(tile_op, count, dtype)
        cce_list.append(
            _source_vf(
                tile_op,
                "DescendProcess",
                dtype,
                count,
                vf_repeat,
                repeat_stride,
                [tensor_value(dst, builder=builder)],
                [tensor_value(dst, builder=builder)],
                1,
                builder=builder,
            )
        )

    result = evaluate_cce_latency(tile_op, cce_list)
    result.metadata.update({
        "source_impl": "SortImpl<MERGE_SORT>/DoFullSort",
        "merge_levels": math.ceil(math.log(repeat, 4)) if repeat > 1 else 0,
        "structure_only": True,
    })
    return result


def _data_copy(
    tile_op: TileOpEntity, src: TileEntity, dst: TileEntity, count: int
) -> list[CceInst]:
    return lower_api_child(
        tile_op,
        TileOpCode.DATA_COPY,
        inputs=[src],
        outputs=[dst],
        attrs={"overload": "count", "count": count},
    )


def _pipe_v(tile_op: TileOpEntity) -> list[CceInst]:
    return lower_api_child(
        tile_op,
        TileOpCode.PIPE_BARRIER,
        inputs=[],
        outputs=[],
        attrs={"pipe": CcePipe.PIPE_V},
    )


def _merge_sort(
    tile_op: TileOpEntity,
    src: TileEntity,
    dst: TileEntity,
    element_lengths: list[int],
    valid_bit: int,
    repeat: int,
) -> list[CceInst]:
    return lower_api_child(
        tile_op,
        TileOpCode.MRGSORT,
        inputs=[src, src, src, src],
        outputs=[dst],
        attrs={
            "element_lengths": element_lengths,
            "valid_bit": valid_bit,
            "repeat_time": repeat,
            "if_exhausted_suspension": False,
        },
    )


__all__ = ["ascend_c_api_sort"]
