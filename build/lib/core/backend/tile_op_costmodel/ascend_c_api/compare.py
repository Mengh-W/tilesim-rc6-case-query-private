# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst
from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, lower_mask_mode
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_compare,
    lower_reg_load_align,
    lower_reg_store_un_align_post,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_source_instruction,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

_A2A3_COMPARE_INST = {
    "EQ": VInst.VCMP_EQ,
    "NE": VInst.VCMP_NE,
    "GE": VInst.VCMPV_GE,
    "GT": VInst.VCMPV_GT,
    "LT": VInst.VCMPV_LT,
    "LE": VInst.VCMPV_LE,
}

_A5_COMPARE_INST = {
    "EQ": VInst.VCMP_EQ,
    "NE": VInst.VCMP_NE,
    "GT": VInst.VCMP_GT,
    "GE": VInst.VCMP_GE,
    "LT": VInst.VCMP_LT,
    "LE": VInst.VCMP_LE,
}

_A5_COMPARE_DTYPES = {DType.INT16, DType.FP16, DType.BF16, DType.INT32, DType.FP32}


@tile_op_handler(TileOpCode.COMPARE, TileOpType.ASCEND_C_API, version=1,
                 arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_compare(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    mode = str(
        tile_op.attrs.get("compare_mode", tile_op.attrs.get("mode", "EQ"))
    ).removeprefix("CMPMODE_")
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    compare_inst = _A5_COMPARE_INST if arch is ArchFamily.A5 else _A2A3_COMPARE_INST
    mode = mode.upper()
    inst = compare_inst.get(mode)
    if inst is None:
        raise NotImplementedError(f"Compare compare_mode {mode!r} is not modeled on {arch.value}")
    if arch is ArchFamily.A5:
        return _lower_a5_compare(tile_op, mode, inst, builder=builder)
    if tile_op.attrs.get("overload") == "mask":
        return lower_mask_mode(
            tile_op,
            inst,
            supported={DType.FP16, DType.FP32},
            operand_kind="binary",
        )
    if len(tile_op.i_operand) < 2:
        raise ValueError("Compare requires two input tensors")
    dtype = tile_op.i_operand[0].data_type_str
    if dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError(f"Compare does not support {dtype.name}; supported: FP16, FP32")
    count = tile_op.attrs.get("count")
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("Compare count must be a non-negative int")

    # dav_c220 CompareCompute converts count to a repeat count with integer
    # division and emits chunks of at most 252 repeats.  It does not enter the
    # vector count-mask protocol used by ordinary unary/binary Level-2 APIs.
    total_repeat = count * dtype.size // 256
    cce_list = []
    while total_repeat > 252:
        cce_list.append(_compare_inst(inst, dtype, 252))
        total_repeat -= 252
    if total_repeat:
        cce_list.append(_compare_inst(inst, dtype, total_repeat))
    return evaluate_cce_latency(tile_op, cce_list)


def _compare_inst(inst: VInst, dtype: DType, repeat: int) -> CceInst:
    return CceInst(inst, dtype=dtype, repeat=repeat, args={
        "dstBlockStride": 1,
        "src0BlockStride": 1,
        "src1BlockStride": 1,
        "dstRepeatStride": 8,
        "src0RepeatStride": 8,
        "src1RepeatStride": 8,
    })


def _lower_a5_compare(tile_op: TileOpEntity, mode: str, terminal: VInst, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 2 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Compare requires two inputs and one packed-mask output")
    src0, src1 = tile_op.i_operand
    dst = tile_op.o_operand[0]
    dtype = src0.data_type_str
    if dtype not in _A5_COMPARE_DTYPES:
        raise NotImplementedError(f"A5 Compare does not support {dtype.name}")
    if src1.data_type_str is not dtype:
        raise ValueError("A5 Compare input dtypes must match")
    if dst.data_type_str not in {DType.INT8, DType.UINT8}:
        raise ValueError("A5 Compare output must be INT8 or UINT8 packed mask data")
    require_ub_operands([src0, src1, dst], "Compare")

    overload = tile_op.attrs.get("overload", "count")
    if overload in {None, "count"}:
        return _lower_a5_compare_count(tile_op, mode, terminal, dtype, builder=builder)
    if overload in {"mask", "mask_array", "mask_scalar"}:
        return _lower_a5_compare_mask(tile_op, mode, terminal, dtype, builder=builder)
    raise NotImplementedError(f"A5 Compare overload {overload!r} is not modeled")


def _lower_a5_compare_count(
    tile_op: TileOpEntity, mode: str, terminal: VInst, dtype: DType,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    count = element_count(tile_op)
    if count * dtype.size % 256:
        raise ValueError("A5 Compare count byte size must be an integer multiple of 256")
    repeat_stride, repeat = repeat_geometry(tile_op, count, dtype)
    mask = mask_value(dtype, builder=builder)
    remaining = scalar_value("remaining", value=count, builder=builder)
    loop, post = _a5_compare_body(
        tile_op, mode, dtype, mask, remaining, repeat, repeat_stride, update_mask=True
    ,    builder=builder,
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="Compare",
        source_impl="VcmpvImpl/Level2",
        terminal=terminal,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=[loop, post],
        config={"overload": "count", "compare_mode": mode, "packed_output": True},
        builder=builder,
    )


def _lower_a5_compare_mask(
    tile_op: TileOpEntity, mode: str, terminal: VInst, dtype: DType,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 0 <= repeat <= 255:
        raise ValueError("A5 Compare repeat_time must be an int in [0, 255]")
    repeat_stride = 256 // dtype.size
    mask_arg = tile_op.attrs.get("mask", repeat_stride)
    if not isinstance(mask_arg, int) and not (
        isinstance(mask_arg, (list, tuple)) and len(mask_arg) == 2
    ):
        raise TypeError("A5 Compare mask must be int or a two-item sequence")
    mask = mask_value(dtype, builder=builder)
    remaining = scalar_value("mask_count", value=repeat_stride, builder=builder)
    prefix = [
        lower_source_instruction(
            "Compare",
            "VecMicroGetMaskReg",
            dst=[mask],
            config={
                "mask": mask_arg,
                "mask_kind": "continuous" if isinstance(mask_arg, int) else "bitmap",
                "is_set_mask": bool(tile_op.attrs.get("is_set_mask", True)),
            },
            reason="predicate_instruction_not_supported_by_vfsimulator",
        )
    ]
    loop, post = _a5_compare_body(
        tile_op, mode, dtype, mask, remaining, repeat, repeat_stride, update_mask=False
    ,    builder=builder,
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="Compare",
        source_impl="CompareLevel0NormalMode",
        terminal=terminal,
        dtype=dtype,
        count=repeat * repeat_stride,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=[*prefix, loop, post],
        config={"overload": "mask", "compare_mode": mode, "packed_output": True},
        builder=builder,
    )


def _a5_compare_body(
    tile_op: TileOpEntity,
    mode: str,
    dtype: DType,
    mask,
    remaining,
    repeat: int,
    repeat_stride: int,
    *,
    update_mask: bool,
    builder=None,
):
    if builder is None:
        builder = VfSegmentBuilder()
    src0_mem = tensor_value(tile_op.i_operand[0], dtype, "src0", builder=builder)
    src1_mem = tensor_value(tile_op.i_operand[1], dtype, "src1", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], tile_op.o_operand[0].data_type_str, "dst", builder=builder)
    src0_reg = reg_value(dtype, "src0_reg", builder=builder)
    src1_reg = reg_value(dtype, "src1_reg", builder=builder)
    result_mask = mask_value(dtype, "result_mask", builder=builder)
    unalign = reg_value(dtype, "unalign", reg_kind="UnalignReg", builder=builder)
    dst_address = scalar_value("dst_address", value=0, builder=builder)
    src0_stride = _repeat_stride(tile_op, "src0_repeat_stride", repeat_stride)
    src1_stride = _repeat_stride(tile_op, "src1_repeat_stride", repeat_stride)
    loop_body = []
    if update_mask:
        loop_body.append(lower_reg_update_mask(mask, remaining, dtype))
    # The FP16/FP32 Level-2 source uses ordinary contiguous LoadAlign,
    # compiled to an unmasked VLDsx1. Block/mask operands belong to Level-0.
    contiguous_count = update_mask and dtype in {DType.FP16, DType.FP32}
    if contiguous_count:
        # VFSim treats load config as annotations. The affine UB view, not
        # post_update_stride, makes each iteration read the next vector.
        for source in (src0_mem, src1_mem):
            source = builder.update_operand(source, shape=tuple(source.shape or [repeat_stride]))
            source = builder.update_operand(source, offsets=tuple([0] * (len(source.shape) - 1) + [f'CompareImpl_repeat * {repeat_stride}']))
    src0_load_args = (
        {"post_update_stride": repeat_stride} if contiguous_count else
        {"mask": mask, "data_copy_mode": "DATA_BLOCK_COPY",
         "block_stride": _block_stride(tile_op, "src0_block_stride"),
         "post_update_stride": src0_stride}
    )
    src1_load_args = (
        {"post_update_stride": repeat_stride} if contiguous_count else
        {"mask": mask, "data_copy_mode": "DATA_BLOCK_COPY",
         "block_stride": _block_stride(tile_op, "src1_block_stride"),
         "post_update_stride": src1_stride}
    )
    loop_body.extend(
        [
            lower_reg_load_align(src0_reg, src0_mem, **src0_load_args),
            lower_reg_load_align(src1_reg, src1_mem, **src1_load_args),
            lower_reg_compare(result_mask, src0_reg, src1_reg, mask, dtype, mode=mode),
            lower_source_instruction(
                "Reg::StoreUnAlign",
                "PSTU",
                src=[dst_mem, result_mask, unalign, dst_address],
                dst=[dst_mem, unalign, dst_address],
                config={"form": f"b{dtype.size * 8}", "post_update_bytes": repeat_stride // 8,
                        "address_mode": "post_update", "address_base": dst_mem.value_id},
                reason="predicate_unaligned_store_not_supported_by_vfsimulator",
            ),
        ]
    )
    loop = VfLoopEntity(count=repeat, unroll=1, body=loop_body, name="CompareImpl_repeat")
    post = lower_reg_store_un_align_post(
        dst_mem, unalign, DType.UINT8,
        address_mode="post_update", post_update_stride=0,
    )
    post.src.append(dst_address.value_id)
    return loop, post


def _repeat_stride(tile_op: TileOpEntity, name: str, default: int) -> int:
    value = tile_op.attrs.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 255:
        raise ValueError(f"A5 Compare {name} must be an int in [0, 255]")
    return value


def _block_stride(tile_op: TileOpEntity, name: str) -> int:
    value = tile_op.attrs.get(name, 1)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 255:
        raise ValueError(f"A5 Compare {name} must be an int in [0, 255]")
    return value


__all__ = ["ascend_c_api_compare"]
