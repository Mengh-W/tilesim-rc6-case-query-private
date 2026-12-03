# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Compose dav_c310 Reg APIs used by public Tensor Reduce APIs."""

import math
from dataclasses import replace
from collections.abc import Callable

from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.common.entity import DType, MemLoc, VfMembarType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfInstEntity, VfLoopEntity, VfMembarEntity, VfNodeEntity

from .continuous import (
    build_structured_cce_inst,
    evaluate_structured_segment,
    mask_value,
    reg_value,
    require_matching_ub_operands,
    scalar_value,
    tensor_value,
)
from ._instruction import lower_source_instruction
from .create_mask import lower_reg_create_mask
from .load_align import lower_reg_load_align
from .reduce_sum import lower_reg_reduce_sum
from .select import lower_reg_select
from .store_un_align import lower_reg_store_un_align
from .store_un_align_post import lower_reg_store_un_align_post
from .store_align import lower_reg_store_align
from .update_mask import lower_reg_update_mask
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

ElementwiseReduceLowerer = Callable[[VfValueEntity, VfValueEntity, VfValueEntity, VfValueEntity, DType], VfInstEntity]
RegisterReduceLowerer = Callable[[VfValueEntity, VfValueEntity, VfValueEntity, DType], VfInstEntity]

_COUNT_DTYPES = {
    "ReduceSum": {DType.FP16, DType.FP32, DType.INT64, DType.UINT64},
    "ReduceMax": {DType.INT16, DType.FP16, DType.INT32, DType.FP32, DType.INT64, DType.UINT64},
    "ReduceMin": {DType.INT16, DType.FP16, DType.INT32, DType.FP32, DType.INT64, DType.UINT64},
}
_HIGH_LEVEL_DTYPES = {
    "ReduceSum": {DType.INT32, DType.FP32, DType.INT64, DType.UINT64},
    "ReduceMax": {
        DType.INT8, DType.UINT8, DType.INT16, DType.FP16, DType.BF16,
        DType.INT32, DType.FP32, DType.INT64, DType.UINT64,
    },
    "ReduceMin": {
        DType.INT8, DType.UINT8, DType.INT16, DType.FP16, DType.BF16,
        DType.INT32, DType.FP32, DType.INT64, DType.UINT64,
    },
}
_EXECUTABLE_COUNT_DTYPES = {
    "ReduceSum": {DType.FP16, DType.FP32},
    "ReduceMax": {DType.INT16, DType.FP16, DType.INT32, DType.FP32},
    "ReduceMin": {DType.INT16, DType.FP16, DType.INT32, DType.FP32},
}
_INIT_VALUES = {
    ("ReduceMax", DType.INT16): -32768,
    ("ReduceMax", DType.FP16): -65504.0,
    ("ReduceMax", DType.INT32): -2147483648,
    ("ReduceMax", DType.FP32): -3.4028234663852886e38,
    ("ReduceMin", DType.INT16): 32767,
    ("ReduceMin", DType.FP16): 65504.0,
    ("ReduceMin", DType.INT32): 2147483647,
    ("ReduceMin", DType.FP32): 3.4028234663852886e38,
}


def lower_tensor_reduce(
    tile_op: TileOpEntity,
    *,
    api_name: str,
    terminal: VInst,
    elementwise_lowerer: ElementwiseReduceLowerer | None = None,
    register_lowerer: RegisterReduceLowerer | None = None,
    builder=None,
) -> TileOpLatency:
    """Lower source-closed public dav_c310 Reduce branches without value-index output."""

    if builder is None:
        builder = VfSegmentBuilder()
    overload = tile_op.attrs.get("overload", "count")
    if overload not in {"count", "high_level"}:
        raise NotImplementedError(
            f"A5 {api_name} Reg API model does not support overload {overload!r}"
        )
    if len(tile_op.i_operand) not in {1, 2} or len(tile_op.o_operand) != 1:
        raise ValueError(f"A5 {api_name} requires source, optional workspace, and one output")
    supported_dtypes = _HIGH_LEVEL_DTYPES[api_name] if overload == "high_level" else _COUNT_DTYPES[api_name]
    dtype = require_dtype(tile_op, supported_dtypes)
    require_matching_ub_operands(
        [tile_op.i_operand[0], *tile_op.o_operand], dtype, api_name
    )
    if overload == "high_level":
        if len(tile_op.i_operand) == 2 and tile_op.i_operand[1].buffer_type is not MemLoc.UB:
            raise NotImplementedError(f"A5 {api_name} workspace must be in UB")
        return _lower_high_level_ar(
            tile_op,
            api_name,
            terminal,
            register_lowerer,
            dtype,
            builder=builder,
        )

    if len(tile_op.i_operand) == 2:
        require_matching_ub_operands([tile_op.i_operand[1]], dtype, api_name)

    count = element_count(tile_op)
    if (
        dtype not in _EXECUTABLE_COUNT_DTYPES[api_name]
        or bool(tile_op.attrs.get("cal_index", False))
    ):
        return _lower_structural_count_reduce(tile_op, api_name, dtype, count, builder=builder)
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[dtype])
    repeat_stride = vector_bytes // dtype.size
    src_mem = tensor_value(tile_op.i_operand[0], dtype, "src", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    if api_name == "ReduceSum":
        return _lower_reduce_sum(
            tile_op, src_mem, dst_mem, dtype, count, repeat_stride, terminal
        ,    builder=builder,
        )
    if elementwise_lowerer is None or register_lowerer is None:
        raise ValueError(f"A5 {api_name} requires elementwise and register reduce lowerers")
    return _lower_reduce_max_min(
        tile_op,
        api_name,
        terminal,
        elementwise_lowerer,
        register_lowerer,
        src_mem,
        dst_mem,
        dtype,
        count,
        repeat_stride,
        builder=builder,
    )


def _lower_high_level_ar(
    tile_op: TileOpEntity,
    api_name: str,
    terminal: VInst,
    register_lowerer: RegisterReduceLowerer | None,
    dtype: DType,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    pattern = tile_op.attrs.get("pattern", "AR")
    if pattern == "DEFAULT":
        pattern = "AR"
    if pattern not in {"AR", "RA"}:
        raise NotImplementedError(f"A5 {api_name} high-level pattern {pattern!r} is not supported")
    src_shape = tile_op.attrs.get("src_shape") or tile_op.i_operand[0].shape
    if not isinstance(src_shape, (list, tuple)) or len(src_shape) != 2:
        raise ValueError(f"A5 {api_name} src_shape must contain [dimA, dimR]")
    dim_a, dim_r = (int(src_shape[0]), int(src_shape[1]))
    if dim_a < 0 or dim_r < 0:
        raise ValueError(f"A5 {api_name} src_shape values must be non-negative")
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[dtype])
    vector_elements = vector_bytes // dtype.size
    block_elements = 32 // dtype.size
    if pattern == "AR" and dim_r == 1:
        return _lower_reduce_copy_out(tile_op, api_name, terminal, dtype, dim_a, builder=builder)
    executable_ar = (
        pattern == "AR"
        and dtype is DType.FP32
        and dim_r <= vector_elements
        and dim_r >= vector_elements // 2
        and dim_r != block_elements
        and (dim_r * dtype.size) % 32 == 0
    )
    if not executable_ar:
        return _lower_structural_high_level_reduce(
            tile_op, api_name, dtype, dim_a, dim_r, pattern
        ,    builder=builder,
        )

    selected_register_lowerer = register_lowerer
    if api_name == "ReduceSum":
        selected_register_lowerer = lower_reg_reduce_sum
    if selected_register_lowerer is None:
        raise ValueError(f"A5 {api_name} requires a register reduce lowerer")
    count = dim_a * dim_r
    src_mem = tensor_value(tile_op.i_operand[0], dtype, "src", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    mask = mask_value(dtype, "row_mask", builder=builder)
    dim_r_scalar = scalar_value("dim_r", value=dim_r, builder=builder)
    src_reg = reg_value(dtype, "src_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    unalign = reg_value(dtype, "dst_unalign", reg_kind="UnalignReg", builder=builder)
    prefix = [lower_reg_update_mask(mask, dim_r_scalar, dtype)]
    loop = VfLoopEntity(
        count=dim_a,
        unroll=1,
        name=f"{api_name}ARLessThanVL_rows",
        body=[
            lower_reg_load_align(src_reg, src_mem),
            selected_register_lowerer(dst_reg, src_reg, mask, dtype),
            lower_reg_store_un_align(
                dst_mem, dst_reg, unalign, dtype, post_update_stride=1
            ),
        ],
    )
    post = lower_reg_store_un_align_post(
        dst_mem, unalign, dtype, post_update_stride=0
    )
    return evaluate_structured_segment(
        tile_op,
        api_name=api_name,
        source_impl="ReduceARLessThanVL",
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=dim_a,
        repeat_stride=vector_elements,
        body=[*prefix, loop, post],
        config={
            "pattern": "AR",
            "dim_a": dim_a,
            "dim_r": dim_r,
            "is_reuse_source": bool(tile_op.attrs.get("is_reuse_source", False)),
        },
        builder=builder,
    )


def _lower_structural_count_reduce(
    tile_op: TileOpEntity, api_name: str, dtype: DType, count: int,
    *,
    builder=None,
) -> TileOpLatency:
    """Preserve source-selected count/index/B64 helpers lacking simulator leaves."""

    if builder is None:
        builder = VfSegmentBuilder()
    cal_index = bool(tile_op.attrs.get("cal_index", False))
    if api_name == "ReduceSum":
        source_impl = "ReduceB64SumImpl"
    elif dtype.size == 8:
        source_impl = "ReduceB64IndexTemplate" if cal_index else "ReduceB64NoIndexTemplate"
    else:
        source_impl = "ReduceIndexTemplate"
    inputs = [tensor_value(item, builder=builder) for item in tile_op.i_operand]
    outputs = [tensor_value(item, builder=builder) for item in tile_op.o_operand]
    body = [
        lower_source_instruction(
            api_name,
            source_impl,
            src=inputs,
            dst=outputs,
            config={"count": count, "cal_index": cal_index, "dtype": dtype.name},
            reason="source_reduce_helper_contains_compound_or_index_leaves_not_supported_by_vfsimulator",
        )
    ]
    repeat_stride = 2 * 256 // dtype.size if dtype.size == 8 else 256 // dtype.size
    repeat = math.ceil(count / repeat_stride) if count else 0
    return evaluate_structured_segment(
        tile_op,
        api_name=api_name,
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={"overload": "count", "cal_index": cal_index, "structure_only": True},
        builder=builder,
    )


def _lower_structural_high_level_reduce(
    tile_op: TileOpEntity,
    api_name: str,
    dtype: DType,
    dim_a: int,
    dim_r: int,
    pattern: str,
    *,
    builder=None,
) -> TileOpLatency:
    """Preserve the exact dav_c310 high-level AR/RA dispatcher selection."""

    if builder is None:
        builder = VfSegmentBuilder()
    b64 = "B64" if dtype.size == 8 else ""
    source_impl = f"{api_name}{pattern}{b64}ReuseSourceCompute"
    inputs = [tensor_value(item, builder=builder) for item in tile_op.i_operand]
    outputs = [tensor_value(item, builder=builder) for item in tile_op.o_operand]
    body = [
        lower_source_instruction(
            api_name,
            source_impl,
            src=inputs,
            dst=outputs,
            config={
                "pattern": pattern,
                "src_shape": [dim_a, dim_r],
                "is_reuse_source": bool(tile_op.attrs.get("is_reuse_source", False)),
                "aligned_inner": (dim_r * dtype.size) % 32 == 0,
            },
            reason="source_reduce_helper_contains_group_or_unaligned_leaves_not_supported_by_vfsimulator",
        )
    ]
    count = dim_a * dim_r
    repeat_stride = (2 if dtype.size == 8 else 1) * 256 // dtype.size
    repeat = math.ceil(count / repeat_stride) if count else 0
    return evaluate_structured_segment(
        tile_op,
        api_name=api_name,
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={
            "pattern": pattern,
            "dim_a": dim_a,
            "dim_r": dim_r,
            "is_reuse_source": bool(tile_op.attrs.get("is_reuse_source", False)),
            "structure_only": True,
        },
        builder=builder,
    )


def _lower_reduce_copy_out(
    tile_op: TileOpEntity,
    api_name: str,
    terminal: VInst,
    dtype: DType,
    dim_a: int,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower the source ``ReduceCopyOutImpl`` byte-copy branch for ``dimR == 1``."""

    if builder is None:
        builder = VfSegmentBuilder()
    byte_count = dim_a * dtype.size
    if byte_count == 0:
        return evaluate_cce_latency(tile_op, [])
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[DType.UINT8])
    repeat = math.ceil(byte_count / vector_bytes)
    src_mem = tensor_value(tile_op.i_operand[0], dtype, "src", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    active = mask_value(DType.UINT8, "copy_mask", builder=builder)
    remaining = scalar_value("copy_bytes", value=byte_count, builder=builder)
    src_reg = reg_value(DType.UINT8, "copy_reg", builder=builder)
    loop = VfLoopEntity(
        count=repeat,
        unroll=1,
        name="ReduceCopyOutImpl_repeat",
        body=[
            lower_reg_update_mask(active, remaining, DType.UINT8),
            lower_reg_load_align(src_reg, src_mem),
            lower_reg_store_align(dst_mem, src_reg, active),
        ],
    )
    return evaluate_structured_segment(
        tile_op,
        api_name=api_name,
        source_impl="ReduceCopyOutImpl",
        terminal=terminal,
        dtype=dtype,
        count=dim_a,
        repeat=repeat,
        repeat_stride=vector_bytes,
        body=[loop],
        config={"pattern": "AR", "dim_a": dim_a, "dim_r": 1, "copy_bytes": byte_count},
        builder=builder,
    )


def _lower_reduce_sum(
    tile_op: TileOpEntity,
    src_mem: VfValueEntity,
    dst_mem: VfValueEntity,
    dtype: DType,
    count: int,
    repeat_stride: int,
    terminal: VInst,
    *,
    builder=None,
) -> TileOpLatency:
    # CANN 9.1 specializes up to four vectors entirely in registers.
    if builder is None:
        builder = VfSegmentBuilder()
    if repeat_stride < count <= 4 * repeat_stride:
        return _lower_small_reduce_sum(
            tile_op, src_mem, dst_mem, dtype, count, repeat_stride, terminal
        ,    builder=builder,
        )
    stage_counts = [count]
    while stage_counts[-1] > repeat_stride:
        stage_counts.append(math.ceil(stage_counts[-1] / repeat_stride))
    if len(stage_counts) > 1 and len(tile_op.i_operand) != 2:
        raise ValueError("A5 ReduceSum count larger than four vectors requires a workspace operand")
    work_mem = (
        tensor_value(tile_op.i_operand[1], dtype, "workspace", builder=builder)
        if len(tile_op.i_operand) == 2
        else None
    )
    src_repeat_stride = tile_op.attrs.get("src_repeat_stride", 8)
    if not isinstance(src_repeat_stride, int) or src_repeat_stride < 0:
        raise ValueError("A5 ReduceSum src_repeat_stride must be a non-negative int")

    body: list[VfNodeEntity] = []
    total_repeat = 0
    for index, stage_count in enumerate(stage_counts):
        stage_repeat = 1 if index == len(stage_counts) - 1 else stage_counts[index + 1]
        stage_src = src_mem if index == 0 else work_mem
        stage_dst = dst_mem if index == len(stage_counts) - 1 else work_mem
        if stage_src is None or stage_dst is None:
            raise ValueError("A5 ReduceSum workspace is required by the selected source stage")
        stride_blocks = src_repeat_stride if index == 0 else 8
        post_update_stride = stride_blocks * 32 // dtype.size
        loop, post = _sum_stage(
            index,
            stage_src,
            stage_dst,
            dtype,
            stage_count,
            stage_repeat,
            post_update_stride,
            builder=builder,
        )
        body.extend([loop, post])
        total_repeat += stage_repeat
        if index != len(stage_counts) - 1:
            body.append(VfMembarEntity(VfMembarType.VST_VLD))
    if count == 0:
        return evaluate_cce_latency(tile_op, [])
    vf_call = build_structured_cce_inst(
        api_name="ReduceSum",
        source_impl="ReduceSumCounterMode",
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=total_repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={
            "shape_scope": 1 if len(stage_counts) == 1 else len(stage_counts) + 3,
            **{f"stage_count_{i}": n for i, n in enumerate(stage_counts)},
            "post_v_s_scalar_extract": True,
        },
        builder=builder,
    )
    from .._scalar import event_allocate, event_sync, event_release
    event = f"{tile_op.magic}:reduce_v_s"
    return evaluate_cce_latency(tile_op, [vf_call, *event_allocate(event),
        *event_sync(event), *event_release(event)])



def _lower_small_reduce_sum(
    tile_op: TileOpEntity, src_mem: VfValueEntity, dst_mem: VfValueEntity, dtype: DType,
    count: int, repeat_stride: int, terminal: VInst,
    *,
    builder=None,
) -> TileOpLatency:
    """CANN ReduceSumCounterMode shapeScope 2/3/4, including MERGING Add."""
    if builder is None:
        builder = VfSegmentBuilder()
    vectors = math.ceil(count / repeat_stride)
    full = mask_value(dtype, "full_mask", builder=builder)
    tail = mask_value(dtype, "tail_mask", builder=builder)
    one = mask_value(dtype, "one_mask", builder=builder)
    remaining = scalar_value("tail_count", value=count - (vectors - 1) * repeat_stride, builder=builder)
    regs = [reg_value(dtype, f"src_reg_{i}", builder=builder) for i in range(vectors)]
    body: list[VfNodeEntity] = [
        lower_reg_create_mask(full, dtype),
        lower_reg_update_mask(tail, remaining, dtype),
        lower_reg_create_mask(one, dtype, pattern="VL1"),
    ]
    stride = tile_op.attrs.get("src_repeat_stride", 8)
    if not isinstance(stride, int) or stride < 0:
        raise ValueError("A5 ReduceSum src_repeat_stride must be a non-negative int")
    for i, reg in enumerate(regs):
        source = builder.operand(replace(src_mem, value_id=f'src_vector_{i}', shape=tuple([repeat_stride]), storage_shape=tuple([max(count, (vectors - 1) * stride * 32 // dtype.size + repeat_stride)]), offsets=tuple([i * stride * 32 // dtype.size])), byte_base=builder.byte_base(src_mem))
        body.append(lower_reg_load_align(reg, source))

    def add(dst, lhs, rhs, mask, merging=False):
        target = reg_value(dtype, "merge_add_result", builder=builder) if merging else dst
        nodes = [VfInstEntity(VInst.VADD.mnemonic, src=[value.value_id for value in [lhs, rhs, mask]], dst=[value.value_id for value in [target]], attrs={
            "source_api": "Reg::Add",
            "mask_merge_mode": "ZEROING",
            "reg_trait": "RegTraitNumOne",
        })]
        if merging:
            nodes.append(lower_source_instruction(
                "Reg::Add<MERGING>", "VMOV", src=[dst, target, mask], dst=[dst],
                config={"mask_merge_mode": "MERGING", "dtype": dtype.name},
                reason="masked_merge_move_not_supported_by_vfsimulator",
            ))
        return nodes

    if vectors == 2:
        body.extend(add(regs[0], regs[0], regs[1], tail, True))
        accumulator = regs[0]
    elif vectors == 3:
        body.extend([*add(regs[0], regs[0], regs[1], full),
                     *add(regs[0], regs[0], regs[2], tail, True)])
        accumulator = regs[0]
    else:
        body.extend([*add(regs[0], regs[0], regs[1], full),
                     *add(regs[2], regs[2], regs[3], tail, True),
                     *add(regs[2], regs[2], regs[0], full)])
        accumulator = regs[2]
    body.extend([lower_reg_reduce_sum(accumulator, accumulator, full, dtype),
                 lower_reg_store_align(dst_mem, accumulator, one)])
    vf_call = build_structured_cce_inst(
        api_name="ReduceSum", source_impl="ReduceSumCounterMode", terminal=terminal,
        dtype=dtype, count=count, repeat=1, repeat_stride=repeat_stride, body=body,
        config={"shape_scope": vectors, "register_vectors": vectors,
                "post_v_s_scalar_extract": True},
        builder=builder,
    )
    from .._scalar import event_allocate, event_sync, event_release
    event = f"{tile_op.magic}:reduce_v_s"
    return evaluate_cce_latency(tile_op, [vf_call, *event_allocate(event),
        *event_sync(event), *event_release(event)])



def _sum_stage(
    index: int,
    src_mem: VfValueEntity,
    dst_mem: VfValueEntity,
    dtype: DType,
    count: int,
    repeat: int,
    post_update_stride: int,
    *,
    builder=None,
) -> tuple[VfLoopEntity, VfInstEntity]:
    if builder is None:
        builder = VfSegmentBuilder()
    mask = mask_value(dtype, f"stage{index}_mask", builder=builder)
    scalar = scalar_value(f"stage{index}_count", value=count, builder=builder)
    src_reg = reg_value(dtype, f"stage{index}_src_reg", builder=builder)
    dst_reg = reg_value(dtype, f"stage{index}_dst_reg", builder=builder)
    unalign = reg_value(dtype, f"stage{index}_unalign", reg_kind="UnalignReg", builder=builder)
    loop_body = [
        lower_reg_update_mask(mask, scalar, dtype),
        lower_reg_load_align(
            src_reg, src_mem, post_update_stride=post_update_stride
        ),
        lower_reg_reduce_sum(dst_reg, src_reg, mask, dtype),
        lower_reg_store_un_align(
            dst_mem, dst_reg, unalign, dtype, post_update_stride=1
        ),
    ]
    return (
        VfLoopEntity(count=repeat, unroll=1, body=loop_body, name=f"ReduceSumCount_stage{index}"),
        lower_reg_store_un_align_post(
            dst_mem, unalign, dtype, post_update_stride=0
        ),
    )


def _lower_reduce_max_min(
    tile_op: TileOpEntity,
    api_name: str,
    terminal: VInst,
    elementwise_lowerer: ElementwiseReduceLowerer,
    register_lowerer: RegisterReduceLowerer,
    src_mem: VfValueEntity,
    dst_mem: VfValueEntity,
    dtype: DType,
    count: int,
    repeat_stride: int,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    repeat = math.ceil(count / repeat_stride) if count else 0
    src_repeat_stride = tile_op.attrs.get("src_repeat_stride", 8)
    if not isinstance(src_repeat_stride, int) or src_repeat_stride < 0:
        raise ValueError(f"A5 {api_name} src_repeat_stride must be a non-negative int")
    post_update_stride = src_repeat_stride * 32 // dtype.size
    full_mask = mask_value(dtype, "full_mask", builder=builder)
    active_mask = mask_value(dtype, "active_mask", builder=builder)
    count_scalar = scalar_value("count", value=count, builder=builder)
    init_scalar = scalar_value("init_value", dtype=dtype, value=_INIT_VALUES[(api_name, dtype)], builder=builder)
    src_reg = reg_value(dtype, "src_reg", builder=builder)
    accumulator = reg_value(dtype, "accumulator", builder=builder)
    tmp_reg = reg_value(dtype, "tmp_reg", builder=builder)
    unalign = reg_value(dtype, "unalign", reg_kind="UnalignReg", builder=builder)
    prefix = [
        lower_reg_create_mask(full_mask, dtype),
        VfInstEntity(
            VInst.VBR.mnemonic, src=[value.value_id for value in [init_scalar]], dst=[value.value_id for value in [accumulator]],
            attrs={"source_api": "Reg::Duplicate", "mask_merge_mode": "IMPLICIT_ALL"},
        ),
    ]
    loop_body = [
        lower_reg_update_mask(active_mask, count_scalar, dtype),
        lower_reg_load_align(
            src_reg, src_mem, post_update_stride=post_update_stride
        ),
        elementwise_lowerer(tmp_reg, accumulator, src_reg, active_mask, dtype),
        lower_reg_select(accumulator, tmp_reg, accumulator, active_mask, dtype),
    ]
    loop = VfLoopEntity(count=repeat, unroll=1, body=loop_body, name=f"{api_name}NoIndex_repeat")
    suffix = [
        register_lowerer(accumulator, accumulator, full_mask, dtype),
        lower_reg_store_un_align(
            dst_mem, accumulator, unalign, dtype, post_update_stride=1
        ),
        lower_reg_store_un_align_post(
            dst_mem, unalign, dtype, post_update_stride=0
        ),
    ]
    return evaluate_structured_segment(
        tile_op,
        api_name=api_name,
        source_impl="ReduceNoIndexTemplate",
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=[*prefix, loop, *suffix],
        config={"cal_index": False},
        builder=builder,
    )


__all__ = ["lower_tensor_reduce"]
