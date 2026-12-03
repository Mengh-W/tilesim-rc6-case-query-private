# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""A2/A3 lowering for Ascend C ``CompareScalar``."""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import element_count
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_compare_scalar,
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
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

_A5_DTYPES = {
    DType.UINT8,
    DType.INT8,
    DType.INT16,
    DType.FP16,
    DType.BF16,
    DType.INT32,
    DType.FP32,
    DType.INT64,
    DType.UINT64,
}
_MODES = {"EQ", "NE", "GT", "GE", "LT", "LE"}


@tile_op_handler(TileOpCode.COMPARE_SCALAR, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_compare_scalar(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_compare_scalar` 的职责。"""
    builder = VfSegmentBuilder()
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_compare_scalar(tile_op, builder=builder)
    if not tile_op.i_operand:
        raise ValueError("CompareScalar requires one input tensor")
    dtype = tile_op.i_operand[0].data_type_str
    if dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("CompareScalar only models FP16/FP32 on dav_c220")
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 0 <= repeat <= 255:
        raise ValueError("CompareScalar repeat_time must be an int in [0, 255]")
    mode = tile_op.attrs.get("compare_mode", "EQ")
    if mode == "EQ":
        inst = VInst.VCMPVS_EQ
    elif mode == "NE":
        inst = VInst.VCMP_NE
    else:
        raise NotImplementedError(f"CompareScalar compare_mode {mode!r} is not modeled")
    def intrinsic(repeat_time: int) -> CceInst:
        return CceInst(inst, dtype=dtype, repeat=repeat_time, args={
            "scalar": tile_op.attrs.get("scalar", 0),
            "dstBlockStride": 1,
            "srcBlockStride": 1,
            "dstRepeatStride": 8,
            "srcRepeatStride": 8,
        })
    if tile_op.attrs.get("count") is None:
        return evaluate_cce_latency(tile_op, [intrinsic(repeat)])

    count = tile_op.attrs["count"]
    if not isinstance(count, int) or count < 0:
        raise ValueError("CompareScalar count must be a non-negative int")
    # dav_c220 CompareScalarCompute uses count * sizeof(T) / 256 and chunks
    # the resulting intrinsic repeats at 252.  There are no mask-state calls
    # in this Level-2 implementation.
    total_repeat = count * dtype.size // 256
    cce_list = []
    while total_repeat > 252:
        cce_list.append(intrinsic(252))
        total_repeat -= 252
    if total_repeat:
        cce_list.append(intrinsic(total_repeat))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_compare_scalar(tile_op: TileOpEntity, *, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 CompareScalar requires one input and one packed-mask output")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    dtype = src.data_type_str
    if dtype not in _A5_DTYPES:
        raise NotImplementedError(f"A5 CompareScalar does not support {dtype.name}")
    if dst.data_type_str is not DType.UINT8:
        raise ValueError("A5 CompareScalar output must be UINT8 packed mask data")
    require_ub_operands([src, dst], "CompareScalar")
    mode = str(tile_op.attrs.get("compare_mode", "EQ")).removeprefix("CMPMODE_").upper()
    if mode not in _MODES:
        raise NotImplementedError(f"A5 CompareScalar mode {mode!r} is not modeled")
    if "scalar" not in tile_op.attrs:
        raise ValueError("A5 CompareScalar requires attrs['scalar']")
    overload = tile_op.attrs.get("overload", "count" if "count" in tile_op.attrs else "mask")
    if overload in {None, "count"}:
        return _lower_a5_compare_scalar_count(tile_op, dtype, mode, builder=builder)
    if overload in {"mask", "mask_array", "mask_scalar"}:
        return _lower_a5_compare_scalar_mask(tile_op, dtype, mode, builder=builder)
    raise NotImplementedError(f"A5 CompareScalar overload {overload!r} is not modeled")


def _lower_a5_compare_scalar_count(
    tile_op: TileOpEntity, dtype: DType, mode: str,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    count = element_count(tile_op)
    repeat_stride, repeat = repeat_geometry(tile_op, count, dtype)
    if dtype.size == 8:
        repeat_stride *= 2
        repeat = (count + repeat_stride - 1) // repeat_stride
        return _a5_compare_scalar_b64(tile_op, dtype, mode, count, repeat_stride, repeat, builder=builder)
    mask = mask_value(dtype, builder=builder)
    remaining = scalar_value("remaining", value=count, builder=builder)
    loop, post = _a5_compare_scalar_body(
        tile_op, dtype, mode, mask, remaining, repeat, repeat_stride, update_mask=True
    ,    builder=builder,
    )
    body = [loop, *([post] if post is not None else [])]
    return evaluate_structured_segment(
        tile_op,
        api_name="CompareScalar",
        source_impl="CompareScalarLevel2",
        terminal=_terminal(mode),
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={"overload": "count", "compare_mode": mode, "packed_output": True},
        builder=builder,
    )


def _lower_a5_compare_scalar_mask(
    tile_op: TileOpEntity, dtype: DType, mode: str,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if dtype.size not in {2, 4}:
        raise NotImplementedError("A5 CompareScalar mask overload supports B16/B32 only")
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 0 <= repeat <= 255:
        raise ValueError("A5 CompareScalar repeat_time must be an int in [0, 255]")
    repeat_stride = 256 // dtype.size
    mask_arg = tile_op.attrs.get("mask", repeat_stride)
    if not isinstance(mask_arg, int) and not (
        isinstance(mask_arg, (list, tuple)) and len(mask_arg) == 2
    ):
        raise TypeError("A5 CompareScalar mask must be int or a two-item sequence")
    mask = mask_value(dtype, builder=builder)
    prefix = [
        lower_source_instruction(
            "CompareScalar",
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
    loop, post = _a5_compare_scalar_body(
        tile_op,
        dtype,
        mode,
        mask,
        scalar_value("mask_count", value=repeat_stride, builder=builder),
        repeat,
        repeat_stride,
        update_mask=False,
        builder=builder,
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="CompareScalar",
        source_impl="CompareScalarLevel0NormalMode",
        terminal=_terminal(mode),
        dtype=dtype,
        count=repeat * repeat_stride,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=[*prefix, loop, post],
        config={"overload": "mask", "compare_mode": mode, "packed_output": True},
        builder=builder,
    )


def _a5_compare_scalar_body(
    tile_op: TileOpEntity,
    dtype: DType,
    mode: str,
    mask: VfValueEntity,
    remaining: VfValueEntity,
    repeat: int,
    repeat_stride: int,
    *,
    update_mask: bool,
    builder=None,
):
    if builder is None:
        builder = VfSegmentBuilder()
    src_mem = tensor_value(tile_op.i_operand[0], dtype, "src", builder=builder)
    dst_mem = tensor_value(tile_op.o_operand[0], DType.UINT8, "dst", builder=builder)
    src_reg = reg_value(dtype, "src_reg", builder=builder)
    result_mask = mask_value(dtype, "result_mask", builder=builder)
    scalar = scalar_value("scalar", dtype=dtype, value=tile_op.attrs["scalar"], builder=builder)
    unalign = reg_value(dtype, "unalign", reg_kind="UnalignReg", builder=builder)
    dst_address = scalar_value("dst_address", value=0, builder=builder)
    loop_body = []
    if update_mask:
        loop_body.append(lower_reg_update_mask(mask, remaining, dtype))
    # Level-2 FP16/FP32 emits the unmasked contiguous VLDsx1 overload.
    # Keep the Level-0 mask/block-stride form separate.
    contiguous_count = update_mask and dtype in {DType.FP16, DType.FP32}
    if contiguous_count:
        # The adapter does not execute post_update_stride config: bind the
        # source address to the real VF loop induction variable explicitly.
        src_mem = builder.update_operand(src_mem, shape=tuple(src_mem.shape or [repeat_stride]))
        src_mem = builder.update_operand(src_mem, offsets=tuple([0] * (len(src_mem.shape) - 1) + [f'CompareScalarImpl_repeat * {repeat_stride}']))
    load_args = (
        {"post_update_stride": repeat_stride} if contiguous_count else
        {"mask": mask, "data_copy_mode": "DATA_BLOCK_COPY",
         "block_stride": _stride(tile_op, "src_block_stride", 1),
         "post_update_stride": _stride(tile_op, "src_repeat_stride", repeat_stride)}
    )
    loop_body.extend(
        [
            lower_reg_load_align(src_reg, src_mem, **load_args),
            lower_reg_compare_scalar(result_mask, src_reg, scalar, mask, dtype, mode=mode),
        ]
    )
    if dtype.size == 1:
        loop_body.append(
            lower_source_instruction(
                "Reg::StoreAlign",
                "PSTS",
                src=[result_mask],
                dst=[dst_mem],
                reason="predicate_aligned_store_not_supported_by_vfsimulator",
            )
        )
        post = None
    else:
        loop_body.append(
            lower_source_instruction(
                "Reg::StoreUnAlign",
                "PSTU",
                src=[dst_mem, result_mask, unalign, dst_address],
                dst=[dst_mem, unalign, dst_address],
                config={"form": f"b{dtype.size * 8}", "post_update_bytes": repeat_stride // 8,
                        "address_mode": "post_update", "address_base": dst_mem.value_id},
                reason="predicate_unaligned_store_not_supported_by_vfsimulator",
            )
        )
        post = lower_reg_store_un_align_post(
            dst_mem, unalign, DType.UINT8,
            address_mode="post_update", post_update_stride=0,
        )
    if post is not None:
        post.src.append(dst_address.value_id)
    return VfLoopEntity(
        count=repeat, unroll=1, body=loop_body, name="CompareScalarImpl_repeat"
    ), post


def _a5_compare_scalar_b64(
    tile_op: TileOpEntity,
    dtype: DType,
    mode: str,
    count: int,
    repeat_stride: int,
    repeat: int,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    dst_mem = tensor_value(tile_op.o_operand[0], DType.UINT8, "dst", builder=builder)
    body = [
        lower_source_instruction(
            "CompareScalar",
            "CompareScalarLevel2B64",
            src=[tensor_value(tile_op.i_operand[0], dtype, "src", builder=builder)],
            dst=[dst_mem],
            config={"compare_mode": mode, "scalar": tile_op.attrs["scalar"]},
            reason="b64_compound_vf_not_supported_by_vfsimulator",
        )
    ]
    return evaluate_structured_segment(
        tile_op,
        api_name="CompareScalar",
        source_impl="CompareScalarLevel2B64",
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={
            "overload": "count",
            "compare_mode": mode,
            "packed_output": True,
            "structure_only": True,
        },
        builder=builder,
    )


def _terminal(mode: str) -> VInst:
    return VInst.VCMPVS_EQ if mode == "EQ" else VInst.VPLACEHOLDER


def _stride(tile_op: TileOpEntity, name: str, default: int) -> int:
    value = tile_op.attrs.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or not 0 <= value <= 255:
        raise ValueError(f"A5 CompareScalar {name} must be an int in [0, 255]")
    return value


__all__ = ["ascend_c_api_compare_scalar"]
