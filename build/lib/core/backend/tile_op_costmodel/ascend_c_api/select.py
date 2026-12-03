# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.vf_costmodel.entity import VfStorageKind
from dataclasses import replace
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, lower_child, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    build_structured_cce_inst,
    lower_reg_create_mask,
    lower_reg_duplicate,
    lower_reg_load_align,
    lower_reg_load_un_align,
    lower_reg_load_un_align_pre,
    lower_reg_local_mem_bar,
    lower_reg_mask_gen_with_reg_tensor,
    lower_reg_mask_interleave,
    lower_reg_mask_un_pack,
    lower_reg_move_mask,
    lower_reg_select,
    lower_reg_store_align,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    require_count_overload,
    require_matching_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_placeholder_instruction,
)
from core.backend.tile_op_costmodel.vector_steps import repeat_for_elements
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe, VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(TileOpCode.SELECT, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_select(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    if tile_op.attrs.get("condition_explicit"):
        raise NotImplementedError(
            "MIR ternary SELECT uses a boolean condition; ASCEND_C_API requires "
            "explicit packed-mask lowering. Use the PLAIN model for this form."
        )
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    supported = (
        {DType.INT16, DType.BF16, DType.INT32, DType.FP16, DType.FP32}
        if arch is ArchFamily.A5
        else {DType.FP16, DType.FP32}
    )
    dtype = require_dtype(tile_op, supported)
    if arch is ArchFamily.A5:
        return _lower_a5_select(tile_op, dtype, builder=builder)

    # dav_c220/A2A3
    args = {
        "selMode": tile_op.attrs.get("sel_mode", "VSEL_CMPMASK_SPR"),
        "dstBlockStride": tile_op.attrs.get("dst_block_stride", 1),
        "src0BlockStride": tile_op.attrs.get("src0_block_stride", 1),
        "src1BlockStride": tile_op.attrs.get("src1_block_stride", 1),
        "dstRepeatStride": tile_op.attrs.get("dst_repeat_stride", 8),
        "src0RepeatStride": tile_op.attrs.get("src0_repeat_stride", 8),
        "src1RepeatStride": tile_op.attrs.get("src1_repeat_stride", 8),
    }
    if tile_op.attrs.get("count") is not None:
        count = element_count(tile_op)
        cce_list = []
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
        if args["selMode"] == "VSEL_TENSOR_TENSOR_MODE":
            # CANN 9.0 dav_c220 materializes the byte-mask UB address in a
            # temporary uint32 vector before loading CMPMASK. The temporary
            # allocation itself is compile-time metadata.
            cce_list.extend(
                lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [0, 32]}).cce_list
            )
            cce_list.append(CceInst(
                VInst.VECTOR_DUP,
                dtype=DType.INT32,
                repeat=1,
                args={"dstBlockStride": 1, "dstRepeatStride": 8},
            ))
            cce_list.append(CceInst(VInst.PIPE_BARRIER, dtype=dtype))
            cce_list.append(CceInst(VInst.SET_CMP_MASK, dtype=DType.UINT8))
            cce_list.append(CceInst(VInst.PIPE_BARRIER, dtype=dtype))
        cce_list.extend(
            lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [0, count]}).cce_list
        )
        cce_list.append(CceInst(VInst.VSEL, dtype=dtype, repeat=1, args=args))
        if args["selMode"] == "VSEL_TENSOR_TENSOR_MODE":
            cce_list.append(CceInst(VInst.PIPE_BARRIER, dtype=dtype))
            cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
        if args["selMode"] != "VSEL_TENSOR_TENSOR_MODE":
            cce_list.extend(
                lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [-1, -1]}).cce_list
            )
        return evaluate_cce_latency(tile_op, cce_list)
    repeat = tile_op.attrs.get("repeat_time")
    if repeat is None:
        repeat = repeat_for_elements(tile_op.context.arc_config, dtype, element_count(tile_op))
    if not isinstance(repeat, int) or repeat < 0:
        raise ValueError("Select repeat_time must be a non-negative int")
    return evaluate_cce_latency(
        tile_op,
        [CceInst(VInst.VSEL, dtype=dtype, repeat=repeat, args=args)],
    )


def _lower_a5_select(tile_op: TileOpEntity, dtype: DType, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    require_count_overload(tile_op, "Select")
    sel_mode = tile_op.attrs.get("sel_mode", "VSEL_CMPMASK_SPR")
    if sel_mode == "VSEL_TENSOR_SCALAR_MODE":
        return _lower_a5_select_mode1(tile_op, dtype, builder=builder)
    if sel_mode == "VSEL_TENSOR_TENSOR_MODE":
        return _lower_a5_select_mode2(tile_op, dtype, builder=builder)
    if sel_mode != "VSEL_CMPMASK_SPR":
        raise NotImplementedError(f"A5 Select sel_mode {sel_mode!r} is not modeled")
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Select VSEL_CMPMASK_SPR requires two inputs and one output")
    require_matching_ub_operands([*tile_op.i_operand, *tile_op.o_operand], dtype, "Select")

    count = element_count(tile_op)
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[dtype])
    repeat_stride = vector_bytes // dtype.size
    repeat_time = (count + repeat_stride - 1) // repeat_stride
    src0_mem = tensor_value(tile_op.i_operand[0], dtype, "src0", builder=builder)
    src1_mem = tensor_value(tile_op.i_operand[1], dtype, "src1", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    temp_mem = builder.operand(VfValueEntity('select_mask_temp', VfStorageKind.UB, DType.UINT64.desc.lower(), storage_object_id='select_mask_temp'))
    src0_reg = reg_value(dtype, "src0_reg", builder=builder)
    src1_reg = reg_value(dtype, "src1_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    select_mask = mask_value(dtype, "select_mask", builder=builder)
    execute_mask = mask_value(dtype, "execute_mask", builder=builder)
    count_scalar = scalar_value("sreg", builder=builder)

    if dtype.size == 2:
        prefix = [
            lower_reg_load_align(select_mask, temp_mem, load_dist="DIST_US"),
        ]
    else:
        unalign = reg_value(DType.UINT8, "select_unalign", reg_kind="UnalignReg", builder=builder)
        select_reg = reg_value(DType.UINT8, "select_reg", builder=builder)
        prefix = [
            lower_reg_load_un_align_pre(unalign, temp_mem, DType.UINT8),
            lower_reg_load_un_align(select_reg, unalign, temp_mem, DType.UINT8),
            lower_reg_mask_gen_with_reg_tensor(select_mask, select_reg, DType.INT32),
        ]

    prefix.extend(_counter_mode_prefix(temp_mem, execute_mask, count_scalar, "SelectWithoutMaskMode0ImplVF", builder=builder))
    loop_body = [
        lower_reg_update_mask(execute_mask, count_scalar, dtype),
        lower_reg_load_align(
            src0_reg,
            src0_mem,
            mask=execute_mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=tile_op.attrs.get("src0_block_stride", 1),
        ),
        lower_reg_load_align(
            src1_reg,
            src1_mem,
            mask=execute_mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=tile_op.attrs.get("src1_block_stride", 1),
        ),
        lower_reg_select(dst_reg, src0_reg, src1_reg, select_mask, dtype),
        lower_reg_store_align(
            dst_mem,
            dst_reg,
            execute_mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=tile_op.attrs.get("dst_block_stride", 1),
        ),
    ]
    loop = VfLoopEntity(
        count=repeat_time,
        unroll=1,
        body=loop_body,
        name="SelectWithoutMaskMode0ImplVF_repeat",
    )
    if count == 0:
        return evaluate_cce_latency(tile_op, [])
    vf_call = build_structured_cce_inst(
        api_name="Select",
        source_impl="SelectWithoutMaskMode0ImplVF",
        terminal=VInst.VSEL,
        dtype=dtype,
        count=count,
        repeat=repeat_time,
        repeat_stride=repeat_stride,
        body=[*prefix, loop],
        config={
            "sel_mode": sel_mode,
            "counter_mode": True,
            "repeat_params": {
                "dst_block_stride": tile_op.attrs.get("dst_block_stride", 1),
                "src0_block_stride": tile_op.attrs.get("src0_block_stride", 1),
                "src1_block_stride": tile_op.attrs.get("src1_block_stride", 1),
                "dst_repeat_stride": tile_op.attrs.get("dst_repeat_stride", 8),
                "src0_repeat_stride": tile_op.attrs.get("src0_repeat_stride", 8),
                "src1_repeat_stride": tile_op.attrs.get("src1_repeat_stride", 8),
            },
        },
        builder=builder,
    )
    return evaluate_cce_latency(
        tile_op,
        [
            *_flag_pair(CcePipe.PIPE_V, CcePipe.PIPE_S),
            *_flag_pair(CcePipe.PIPE_S, CcePipe.PIPE_V),
            vf_call,
        ],
    )


def _lower_a5_select_mode1(tile_op: TileOpEntity, dtype: DType, *, builder=None) -> TileOpLatency:
    """Lower dav_c310 ``SelectWithoutMaskMode1ImplVF`` (tensor/scalar)."""

    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Select VSEL_TENSOR_SCALAR_MODE requires selector, source, and output")
    if "scalar" not in tile_op.attrs:
        raise ValueError("A5 Select VSEL_TENSOR_SCALAR_MODE requires attrs['scalar']")
    selector, src = tile_op.i_operand
    require_matching_ub_operands([src, tile_op.o_operand[0]], dtype, "Select")
    if selector.buffer_type is not MemLoc.UB or selector.data_type_str not in {
        DType.UINT8, DType.INT16, DType.INT32, DType.UINT64,
    }:
        raise NotImplementedError("A5 Select mode1 selector must be a B8/B16/B32/B64 UB tensor")

    count, repeat_stride, repeat_time = _a5_select_geometry(tile_op, dtype)
    selector_mem = tensor_value(selector, selector.data_type_str, "selector", builder=builder)
    src_mem = tensor_value(src, dtype, "src0", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    temp_mem = builder.operand(VfValueEntity('select_count_temp', VfStorageKind.UB, DType.UINT64.desc.lower(), storage_object_id='select_count_temp'))
    src_reg = reg_value(dtype, "src0_reg", builder=builder)
    scalar_reg = reg_value(dtype, "scalar_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    select_mask = mask_value(dtype, "select_mask", builder=builder)
    execute_mask = mask_value(dtype, "execute_mask", builder=builder)
    count_scalar = scalar_value("sreg", builder=builder)
    scalar_arg = scalar_value("scalar", dtype=dtype, value=tile_op.attrs["scalar"], builder=builder)
    prefix = [
        *_counter_mode_prefix(temp_mem, execute_mask, count_scalar, "SelectWithoutMaskMode1ImplVF", builder=builder),
        lower_reg_duplicate(scalar_reg, scalar_arg, None, dtype, source_kind="scalar"),
    ]
    loop = VfLoopEntity(
        count=repeat_time,
        unroll=1,
        name="SelectWithoutMaskMode1ImplVF_repeat",
        body=[
            lower_reg_update_mask(execute_mask, count_scalar, dtype),
            *_selector_mask_load(dtype, selector_mem, select_mask, builder=builder),
            lower_reg_load_align(
                src_reg, src_mem, mask=execute_mask, data_copy_mode="DATA_BLOCK_COPY",
                block_stride=tile_op.attrs.get("src0_block_stride", 1),
            ),
            lower_reg_select(dst_reg, src_reg, scalar_reg, select_mask, dtype),
            lower_reg_store_align(
                dst_mem, dst_reg, execute_mask, data_copy_mode="DATA_BLOCK_COPY",
                block_stride=tile_op.attrs.get("dst_block_stride", 1),
            ),
        ],
    )
    return _evaluate_a5_select(
        tile_op, dtype, count, repeat_stride, repeat_time,
        "SelectWithoutMaskMode1ImplVF", [*prefix, loop],
        [*_flag_pair(CcePipe.PIPE_S, CcePipe.PIPE_V)],
        "VSEL_TENSOR_SCALAR_MODE",
        builder=builder,
    )


def _lower_a5_select_mode2(tile_op: TileOpEntity, dtype: DType, *, builder=None) -> TileOpLatency:
    """Lower dav_c310 ``SelectWithoutMaskMode2ImplVF`` (tensor/tensor)."""

    if builder is None:
        builder = VfSegmentBuilder()
    if dtype in {DType.FP16, DType.FP32}:
        return _lower_a5_select_mode2_count(tile_op, dtype, builder=builder)

    if len(tile_op.i_operand) != 3 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Select VSEL_TENSOR_TENSOR_MODE requires two sources, selector, and output")
    src0, src1, selector = tile_op.i_operand
    require_matching_ub_operands([src0, src1, tile_op.o_operand[0]], dtype, "Select")
    if selector.buffer_type is not MemLoc.UB:
        raise NotImplementedError("A5 Select mode2 selector must be a UB tensor")

    count, repeat_stride, repeat_time = _a5_select_geometry(tile_op, dtype)
    selector_mem = tensor_value(selector, selector.data_type_str, "selector", builder=builder)
    src0_mem = tensor_value(src0, dtype, "src0", builder=builder)
    src1_mem = tensor_value(src1, dtype, "src1", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    temp_mem = builder.operand(VfValueEntity('select_count_temp', VfStorageKind.UB, DType.UINT64.desc.lower(), storage_object_id='select_count_temp'))
    src0_reg = reg_value(dtype, "src0_reg", builder=builder)
    src1_reg = reg_value(dtype, "src1_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    select_mask = mask_value(dtype, "select_mask", builder=builder)
    execute_mask = mask_value(dtype, "execute_mask", builder=builder)
    count_scalar = scalar_value("sreg", builder=builder)
    prefix = _counter_mode_prefix(
        temp_mem, execute_mask, count_scalar, "SelectWithoutMaskMode2ImplVF"
    ,    builder=builder,
    )
    loop = VfLoopEntity(
        count=repeat_time,
        unroll=1,
        name="SelectWithoutMaskMode2ImplVF_repeat",
        body=[
            lower_reg_update_mask(execute_mask, count_scalar, dtype),
            *_selector_mask_load(dtype, selector_mem, select_mask, builder=builder),
            lower_reg_load_align(
                src0_reg, src0_mem, mask=execute_mask, data_copy_mode="DATA_BLOCK_COPY",
                block_stride=tile_op.attrs.get("src0_block_stride", 1),
            ),
            lower_reg_load_align(
                src1_reg, src1_mem, mask=execute_mask, data_copy_mode="DATA_BLOCK_COPY",
                block_stride=tile_op.attrs.get("src1_block_stride", 1),
            ),
            lower_reg_select(dst_reg, src0_reg, src1_reg, select_mask, dtype),
            lower_reg_store_align(
                dst_mem, dst_reg, execute_mask, data_copy_mode="DATA_BLOCK_COPY",
                block_stride=tile_op.attrs.get("dst_block_stride", 1),
            ),
        ],
    )
    return _evaluate_a5_select(
        tile_op, dtype, count, repeat_stride, repeat_time,
        "SelectWithoutMaskMode2ImplVF", [*prefix, loop],
        [*_flag_pair(CcePipe.PIPE_V, CcePipe.PIPE_S), *_flag_pair(CcePipe.PIPE_S, CcePipe.PIPE_V)],
        "VSEL_TENSOR_TENSOR_MODE",
        builder=builder,
    )


def _lower_a5_select_mode2_count(tile_op: TileOpEntity, dtype: DType, *, builder=None) -> TileOpLatency:
    """CANN 9.1 SelectMode2Level2 count overload, with actual UB views.

    FP32 pairs two vectors per selector load, while FP16 consumes one vector.
    Loop names are VFSim induction variables used by each affine UB offset;
    the addresses therefore advance in the submitted program, not only in
    descriptive instruction attributes.
    """
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 3 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Select VSEL_TENSOR_TENSOR_MODE requires two sources, selector, and output")
    src0, src1, selector = tile_op.i_operand
    dst = tile_op.o_operand[0]
    require_matching_ub_operands([src0, src1, dst], dtype, "Select")
    if selector.buffer_type is not MemLoc.UB:
        raise NotImplementedError("A5 Select mode2 selector must be a UB tensor")
    if selector.data_type_str not in {DType.UINT8, DType.INT16, DType.INT32, DType.UINT64}:
        raise NotImplementedError("A5 Select count selector must use an B8/B16/B32/B64 packed-bit storage")
    count, stride, repeats = _a5_select_geometry(tile_op, dtype)
    if count == 0:
        return evaluate_cce_latency(tile_op, [])

    def view(tensor, label, element_offset, *, byte_view=False, width=stride):
        base = tensor_value(tensor, DType.UINT8 if byte_view else dtype, label, builder=builder)
        elements = 1
        for dim in tensor.shape:
            elements *= int(dim)
        extent = elements * tensor.data_type_str.size if byte_view else elements
        return builder.operand(replace(base, value_id=label, shape=tuple([width]), storage_shape=tuple([extent]), offsets=tuple([element_offset])), byte_base=builder.byte_base(base))

    remaining = scalar_value("select_remaining", value=count, builder=builder)
    execute = mask_value(dtype, "execute_mask", builder=builder)

    def load_selector(mask, offset, label):
        memory = view(selector, label, offset, byte_view=True, width=16)
        # Predicate loads are PLDS, never numeric VLDS/VLDUS.  VFSim does
        # not yet model this mask path; retain it as an explicit placeholder.
        return lower_placeholder_instruction(
            "Reg::LoadAlign<MaskReg>", "PLDS", src=[memory], dst=[mask],
            config={"load_dist": "DIST_US", "mask_element_bits": 8},
            reason="predicate_instruction_not_supported_by_vfsimulator",
        )

    def vector(mask, offset, label):
        lhs = reg_value(dtype, label + "_lhs", builder=builder)
        rhs = reg_value(dtype, label + "_rhs", builder=builder)
        result = reg_value(dtype, label + "_result", builder=builder)
        return [
            lower_reg_update_mask(execute, remaining, dtype),
            lower_reg_load_align(lhs, view(src0, label + "_src0", offset)),
            lower_reg_load_align(rhs, view(src1, label + "_src1", offset)),
            lower_reg_select(result, lhs, rhs, mask, dtype),
            lower_reg_store_align(view(dst, label + "_dst", offset), result, execute),
        ]

    body = []
    pairs, tail = (repeats // 2, repeats % 2) if dtype is DType.FP32 else (0, 0)
    if dtype is DType.FP32:
        full = mask_value(DType.UINT8, "select_full_b8", builder=builder)
        body.append(lower_reg_create_mask(full, DType.UINT8))
        if pairs:
            iv = "select_pair_i"
            packed = mask_value(DType.UINT8, "select_packed", builder=builder)
            mask0, mask1 = mask_value(dtype, "select_mask0", builder=builder), mask_value(dtype, "select_mask1", builder=builder)
            body.append(VfLoopEntity(count=pairs, unroll=1, name=iv, body=[
                load_selector(packed, f"{iv} * 16", "pair_selector"),
                lower_reg_mask_interleave(mask0, mask1, packed, full, DType.INT16),
                *vector(mask0, f"{iv} * {2 * stride}", "pair0"),
                *vector(mask1, f"{iv} * {2 * stride} + {stride}", "pair1"),
            ]))
        if tail:
            mask = mask_value(dtype, "select_tail_mask", builder=builder)
            body.append(VfLoopEntity(count=1, unroll=1, name="select_tail_i", body=[
                load_selector(mask, pairs * 16, "tail_selector"),
                lower_reg_mask_un_pack(mask, mask),
                *vector(mask, pairs * 2 * stride, "tail"),
            ]))
    else:
        iv = "select_vector_i"
        mask = mask_value(dtype, "select_mask", builder=builder)
        body.append(VfLoopEntity(count=repeats, unroll=1, name=iv, body=[
            load_selector(mask, f"{iv} * 16", "vector_selector"),
            *vector(mask, f"{iv} * {stride}", "vector"),
        ]))
    vf_call = build_structured_cce_inst(
        api_name="Select", source_impl="SelectMode2Level2", terminal=VInst.VSEL,
        dtype=dtype, count=count, repeat=repeats, repeat_stride=stride,
        body=body, config={"sel_mode": "VSEL_TENSOR_TENSOR_MODE",
                           "counter_mode": False, "pair_loops": pairs, "tail_vectors": tail},
        builder=builder,
    )
    return evaluate_cce_latency(tile_op, [vf_call])


def _a5_select_geometry(tile_op: TileOpEntity, dtype: DType) -> tuple[int, int, int]:
    count = element_count(tile_op)
    vector_bytes = int(tile_op.context.arc_config.vec_config.vec_size_single_repeat[dtype])
    repeat_stride = vector_bytes // dtype.size
    return count, repeat_stride, (count + repeat_stride - 1) // repeat_stride


def _counter_mode_prefix(
    temp_mem: VfValueEntity, execute_mask: VfValueEntity, count_scalar: VfValueEntity, source_impl: str,
    *,
    builder=None,
) -> list:
    if builder is None:
        builder = VfSegmentBuilder()
    barrier_token = scalar_value("select_mask_barrier", builder=builder)
    return [
        lower_reg_move_mask(execute_mask, DType.INT16),
        lower_reg_store_align(temp_mem, execute_mask, store_dist="DIST_PACK"),
        lower_reg_local_mem_bar(
            "VEC_STORE", "SCALAR_LOAD", dependencies=[temp_mem], tokens=[barrier_token]
        ),
        lower_placeholder_instruction(
            source_impl, "SCALAR_LOAD", src=[temp_mem, barrier_token], dst=[count_scalar],
            reason="scalar_load_not_supported_by_vfsimulator",
        ),
    ]


def _selector_mask_load(dtype: DType, selector_mem: VfValueEntity, select_mask: VfValueEntity, *, builder=None) -> list:
    if builder is None:
        builder = VfSegmentBuilder()
    if dtype.size == 2:
        return [lower_reg_load_align(select_mask, selector_mem, load_dist="DIST_US")]
    selector_unalign = reg_value(DType.UINT8, "selector_unalign", reg_kind="UnalignReg", builder=builder)
    selector_reg = reg_value(DType.UINT8, "selector_reg", builder=builder)
    return [
        lower_reg_load_un_align_pre(selector_unalign, selector_mem, DType.UINT8),
        lower_reg_load_un_align(selector_reg, selector_unalign, selector_mem, DType.UINT8),
        lower_reg_mask_gen_with_reg_tensor(select_mask, selector_reg, DType.INT32),
    ]


def _evaluate_a5_select(
    tile_op: TileOpEntity,
    dtype: DType,
    count: int,
    repeat_stride: int,
    repeat_time: int,
    source_impl: str,
    body: list,
    prefix_cce: list[CceInst],
    sel_mode: str,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if count == 0:
        return evaluate_cce_latency(tile_op, [])
    vf_call = build_structured_cce_inst(
        api_name="Select", source_impl=source_impl, terminal=VInst.VSEL,
        dtype=dtype, count=count, repeat=repeat_time, repeat_stride=repeat_stride,
        body=body, config={"sel_mode": sel_mode, "counter_mode": True},
        builder=builder,
    )
    return evaluate_cce_latency(tile_op, [*prefix_cce, vf_call])


def _flag_pair(src: CcePipe, dst: CcePipe) -> list[CceInst]:
    args = {"cce_args": [src.value, dst.value, 0]}
    return [CceInst(VInst.SET_FLAG, args=args), CceInst(VInst.WAIT_FLAG, args=args)]


__all__ = ["ascend_c_api_select"]
