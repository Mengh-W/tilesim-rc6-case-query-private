# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_create_mask,
    lower_reg_gather_mask,
    lower_reg_store_un_align,
    lower_reg_store_un_align_post,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    require_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_source_instruction,
)
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.arch.names import ArchFamily
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

_SUPPORTED = {DType.FP16, DType.BF16, DType.INT16, DType.FP32, DType.INT32}


@tile_op_handler(TileOpCode.GATHER_MASK, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_gather_mask(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_gather_mask` 的职责。"""
    builder = VfSegmentBuilder()
    operands = tile_op.i_operand
    if not operands or not tile_op.o_operand:
        raise ValueError("GatherMask requires src0 and one dst output")
    dtype = operands[0].data_type_str
    if not isinstance(dtype, DType) or dtype not in _SUPPORTED:
        names = ", ".join(item.name for item in sorted(_SUPPORTED, key=lambda item: item.name))
        raise NotImplementedError(f"GatherMask supports {names} only")

    attrs = tile_op.attrs
    src1_pattern = attrs.get("src1_pattern")
    if src1_pattern is None:
        raise ValueError("GatherMask requires attrs['src1_pattern'] in [1, 7]")
    if not isinstance(src1_pattern, int) or isinstance(src1_pattern, bool) or not 1 <= src1_pattern <= 7:
        raise ValueError("GatherMask src1_pattern must be an int in [1, 7]")

    reduce_mode = attrs.get("reduce_mode", False)
    if not isinstance(reduce_mode, bool):
        raise TypeError("GatherMask reduce_mode must be bool")
    mask = attrs.get("mask", 0)
    if mask is None:
        mask = 0
    if not isinstance(mask, int) or isinstance(mask, bool) or mask < 0:
        raise ValueError("GatherMask mask must be a non-negative int")

    repeat = attrs.get("repeat_time")
    if repeat is None:
        raise ValueError("GatherMask requires attrs['repeat_time']")
    repeat = resolve_symbolic_int(repeat, attrs, "GatherMask repeat_time", lo=0, hi=255)
    src0_block_stride = _int_attr(attrs, "src0_block_stride", 1)
    src0_repeat_stride = _int_attr(attrs, "src0_repeat_stride", 8)
    src1_repeat_stride = _int_attr(attrs, "src1_repeat_stride", 0)

    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_gather_mask(
            tile_op,
            dtype,
            src1_pattern,
            reduce_mode,
            mask,
            repeat,
            src0_block_stride,
            src0_repeat_stride,
            src1_repeat_stride,
            builder=builder,
        )

    cce_list = []
    if reduce_mode:
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    else:
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [0, mask]}).cce_list)
    cce_list.append(
        CceInst(
            VInst.VREDUCEV2,
            dtype=dtype,
            repeat=repeat,
            args={
                "cce_args": [
                    src1_pattern,
                    src0_block_stride,
                    src0_repeat_stride,
                    src1_repeat_stride,
                ]
            },
        )
    )
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_gather_mask(
    tile_op: TileOpEntity,
    dtype: DType,
    pattern: int,
    reduce_mode: bool,
    mask_count: int,
    repeat: int,
    src0_block_stride: int,
    src0_repeat_stride: int,
    src1_repeat_stride: int,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 GatherMask immediate-pattern overload requires one input and one output")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if dst.data_type_str is not dtype:
        raise ValueError("A5 GatherMask input and output dtypes must match")
    require_ub_operands([src, dst], "GatherMask")

    repeat_stride = 256 // dtype.size
    src_mem = tensor_value(src, dtype, "src", builder=builder)
    dst_mem = tensor_value(dst, dtype, "dst", builder=builder)
    src_reg = reg_value(dtype, "src_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    load_mask = mask_value(dtype, "load_mask", builder=builder)
    pattern_mask = mask_value(dtype, "pattern_mask", builder=builder)
    unalign = reg_value(dtype, "unalign", reg_kind="UnalignReg", builder=builder)
    prefix = []
    if not reduce_mode:
        prefix.append(lower_reg_create_mask(load_mask, dtype))
    ar = scalar_value("gather_reserved_bytes", builder=builder)
    if pattern != 7 or reduce_mode:
        prefix.append(lower_source_instruction("Reg::ClearSpr", "SPRCLR", dst=[ar],
            config={"special_register": "AR", "value": 0},
            reason="special_register_state_not_supported_by_vfsimulator"))
    if pattern != 7:
        prefix.append(lower_source_instruction("Reg::MoveMask", f"MOVP_B{dtype.size * 8}",
            dst=[pattern_mask], config={"src1_pattern": pattern},
            reason="predicate_instruction_not_supported_by_vfsimulator"))
        if not reduce_mode:
            prefix.append(lower_source_instruction("Reg::MaskAnd", "PAND", src=[pattern_mask, load_mask, load_mask],
                dst=[pattern_mask], reason="predicate_instruction_not_supported_by_vfsimulator"))

    def block_load(post_update):
        return lower_source_instruction("Reg::LoadAlign", "VSLDB", src=[src_mem, load_mask], dst=[src_reg],
            config={"block_stride": src0_block_stride, "repeat_stride_blocks": src0_repeat_stride,
                    "post_update": post_update}, reason="data_block_load_not_supported_by_vfsimulator")

    def squeeze(mask):
        node = lower_reg_gather_mask(dst_reg, src_reg, mask, dtype)
        node.src.append(ar.value_id)
        node.dst.append(ar.value_id)
        node.attrs.update(gather_mode="STORE_REG", special_register="AR")
        return node

    def compressed_store(value):
        node = lower_reg_store_un_align(dst_mem, value, unalign, dtype, address_mode="fixed")
        node.src.append(ar.value_id)
        node.attrs.update(length_source="AR", gather_mode="STORE_REG")
        return node

    if reduce_mode:
        inner_repeat = (mask_count + repeat_stride - 1) // repeat_stride
        remaining = scalar_value("mask_remaining", value=mask_count, builder=builder)
        execute_mask = load_mask if pattern == 7 else mask_value(dtype, "execute_mask", builder=builder)
        inner_body = [
            lower_reg_update_mask(load_mask, remaining, dtype),
            block_load(False),
        ]
        if pattern != 7:
            inner_body.append(
                lower_source_instruction(
                    "Reg::MaskAnd",
                    "PAND",
                    src=[pattern_mask, load_mask, load_mask],
                    dst=[execute_mask],
                    reason="predicate_instruction_not_supported_by_vfsimulator",
                )
            )
        inner_body.extend(
            [
                squeeze(execute_mask),
                compressed_store(dst_reg),
            ]
        )
        inner_loop = VfLoopEntity(
            count=inner_repeat,
            unroll=1,
            body=inner_body,
            name="GatherMask_inner_repeat",
        )
        loop = VfLoopEntity(
            count=repeat,
            unroll=1,
            body=[inner_loop],
            name="GatherMask_outer_repeat",
        )
        source_impl = "GatherMaskAllReduceElePerVec" if pattern == 7 else "GatherMaskSqueezeReduceTmpBuffer"
    else:
        active_mask = load_mask if pattern == 7 else pattern_mask
        loop_body = [
            block_load(True)
        ]
        if pattern != 7:
            loop_body.append(squeeze(active_mask))
            store_reg = dst_reg
        else:
            store_reg = src_reg
        loop_body.append(compressed_store(store_reg) if pattern != 7 else
            lower_reg_store_un_align(dst_mem, store_reg, unalign, dtype,
                                     address_mode="post_update", post_update_stride=repeat_stride))
        loop = VfLoopEntity(
            count=repeat,
            unroll=1,
            body=loop_body,
            name="GatherMask_repeat",
        )
        source_impl = "GatherMaskAllNormalElePerVec" if pattern == 7 else "GatherMaskSqueezeNormalTmpBuffer"

    # Source addressing is in 32-byte blocks; never interpret repeat stride
    # 8 as eight tensor elements. These views remain visible in diagnostics.
    source_offset = (
        f"GatherMask_outer_repeat * {src0_repeat_stride * 32 // dtype.size} + GatherMask_inner_repeat * {8 * src0_block_stride * 32 // dtype.size}"
        if reduce_mode else f"GatherMask_repeat * {src0_repeat_stride * 32 // dtype.size}"
    )
    src_mem = builder.update_operand(src_mem, offsets=tuple([0] * (len(src_mem.shape) - 1) + [source_offset]))
    post = lower_reg_store_un_align_post(
        dst_mem,
        unalign,
        dtype,
        address_mode="fixed" if reduce_mode or pattern != 7 else "post_update",
        post_update_stride=None if reduce_mode or pattern != 7 else 0,
    )
    if tile_op.context.evaluate_cce:
        raise NotImplementedError("A5 GatherMask requires VSLDB/VSQZ/unaligned stores and AR state; no complete VFSim timing")
    result = evaluate_structured_segment(
        tile_op,
        api_name="GatherMask",
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=repeat * repeat_stride,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=[*prefix, loop, post],
        config={
            "overload": "immediate_pattern",
            "src1_pattern": pattern,
            "reduce_mode": reduce_mode,
            "mask": mask_count,
            "src0_block_stride": src0_block_stride,
            "src0_repeat_stride": src0_repeat_stride,
            "src1_repeat_stride": src1_repeat_stride,
            "reserved_count_source": "AR",
            "structure_only": True,
        },
        builder=builder,
    )
    if pattern != 7 and dtype in {DType.FP16, DType.FP32}:
        byte = {1: 0x55, 2: 0xaa, 3: 0x11, 4: 0x22, 5: 0x44, 6: 0x88}[pattern]
        bitmap = int.from_bytes(bytes([byte]) * 8, "little")
        high = bitmap if dtype.size == 2 else 0
        setup = lower_child(tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [high, bitmap]})
        result.cce_list = [*setup.cce_list, *result.cce_list]
    if reduce_mode or pattern != 7:
        result.cce_list.append(CceInst(VInst.GET_AR, dtype=DType.UINT64,
            args={"src": "AR", "dst": "reserved_count", "after_vf": True}))
    else:
        result.cce_list.append(CceInst(VInst.SCALAR_OP, dtype=DType.UINT64,
            args={"op": "MOV", "src": repeat * mask_count, "dst": "reserved_count"}))
    return result


def _int_attr(attrs: dict, name: str, default: int) -> int:
    """处理 `_int_attr` 的职责。"""
    value = attrs.get(name, default)
    if value is None:
        value = default
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"GatherMask {name} must be a non-negative int")
    return value


__all__ = ["ascend_c_api_gather_mask"]
