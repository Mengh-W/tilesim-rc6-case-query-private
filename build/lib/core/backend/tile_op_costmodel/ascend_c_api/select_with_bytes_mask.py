# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from .reg_api.continuous import indexed_tensor_value
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_load_align,
    lower_reg_compare_scalar,
    lower_reg_mask_de_interleave,
    lower_reg_mask_un_pack,
    lower_reg_select,
    lower_reg_store_align,
    lower_reg_update_mask,
    lower_source_instruction,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
)
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce, tile_op_handler
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(
    TileOpCode.SELECT_WITH_BYTES_MASK,
    TileOpType.ASCEND_C_API,
    version=1,
    arch=[ArchFamily.A2_A3, ArchFamily.A5],
)
def ascend_c_api_select_with_bytes_mask(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_select_with_bytes_mask` 的职责。"""

    builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 3 or len(tile_op.o_operand) != 1:
        raise ValueError("SelectWithBytesMask requires src, mask, workspace, and one output")
    src, mask, workspace = tile_op.i_operand
    dst = tile_op.o_operand[0]
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or dst.data_type_str is not dtype:
        raise NotImplementedError("SelectWithBytesMask supports matching FP16 or FP32 src/dst")
    if mask.data_type_str.size not in {1, 2, 4}:
        raise NotImplementedError("SelectWithBytesMask mask dtype must occupy 1, 2, or 4 bytes")

    first_axis = _positive_int(tile_op, "first_axis")
    src_last_axis = _positive_int(tile_op, "src_last_axis")
    mask_last_axis = _positive_int(tile_op, "mask_last_axis")
    if mask_last_axis < src_last_axis:
        raise ValueError("SelectWithBytesMask requires mask_last_axis >= src_last_axis")
    total_count = _tensor_elements(src)
    if first_axis * src_last_axis != total_count:
        raise ValueError("SelectWithBytesMask shape info does not match the source tensor size")
    if _tensor_elements(dst) < total_count:
        raise ValueError("SelectWithBytesMask output tensor is smaller than the source tensor")
    if _tensor_elements(mask) < first_axis * mask_last_axis:
        raise ValueError("SelectWithBytesMask mask tensor is smaller than its shape info")

    scalar = tile_op.attrs.get("scalar")
    if not isinstance(scalar, (int, float)) or isinstance(scalar, bool):
        raise TypeError("SelectWithBytesMask scalar must be int or float")
    scalar_side = tile_op.attrs.get("scalar_side")
    if scalar_side not in {"src0", "src1"}:
        raise ValueError("SelectWithBytesMask scalar_side must be src0 or src1")
    is_reuse_mask = tile_op.attrs.get("is_reuse_mask", True)
    if not isinstance(is_reuse_mask, bool):
        raise TypeError("SelectWithBytesMask is_reuse_mask must be bool")

    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_select_with_bytes_mask(
            tile_op,
            src=src,
            mask_tensor=mask,
            dst=dst,
            scalar_value_arg=float(scalar),
            reverse=scalar_side == "src0",
            first_axis=first_axis,
            src_last_axis=src_last_axis,
            mask_last_axis=mask_last_axis,
            builder=builder,
        )

    if src_last_axis != mask_last_axis:
        raise NotImplementedError(
            "SelectWithBytesMask non-aligned axes require GatherMask<uint16_t>; "
            "the dav_c220 GatherMask implementation is not present in ascend_c_api_lib"
        )

    workspace_bytes = _tensor_elements(workspace) * workspace.data_type_str.size
    configured_bytes = tile_op.attrs.get("tmp_buffer_bytes")
    if configured_bytes is not None and configured_bytes != workspace_bytes:
        raise ValueError("SelectWithBytesMask tmp_buffer_bytes must match the workspace tensor size")
    if workspace_bytes < 1024:
        raise ValueError("SelectWithBytesMask workspace must contain at least 1024 bytes")
    loop_size = ((workspace_bytes - 256) // DType.FP16.size // 32) * 32
    loop_size = min(loop_size, 255 * 256 // DType.FP16.size)
    if loop_size <= 0:
        raise ValueError("SelectWithBytesMask workspace leaves no calculation buffer")

    cce_list = []
    cce_list.extend(_select_barrier(tile_op))
    cce_list.extend(_select_lower(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)

    # InitScalarSelectMask(tmpTensor, src1).
    init_count = 256 // dtype.size
    cce_list.extend(_select_mask(tile_op, init_count))
    tmp_scalar = _select_tensor(tile_op, "tmp_scalar", dtype, init_count)
    cce_list.extend(
        _select_lower(
            tile_op,
            TileOpCode.DUPLICATE,
            outputs=[tmp_scalar],
            attrs={"count": init_count, "scalar": scalar, "is_set_mask": False},
            version=1,
        ).cce_list
    )
    cce_list.extend(_select_barrier(tile_op))
    cce_list.extend(
        _select_lower(
            tile_op,
            TileOpCode.SET_CMP_MASK,
            inputs=[tmp_scalar],
            version=1,
        ).cce_list
    )
    cce_list.extend(_select_barrier(tile_op))

    # SelectWithBytesMaskLoopImpl.
    reinterpret_dtype = {
        1: DType.UINT8,
        2: DType.INT16,
        4: DType.FP32,
    }[mask.data_type_str.size]
    reverse = scalar_side == "src0"
    offset = 0
    while offset < total_count:
        cal_size = min(loop_size, total_count - offset)
        src_chunk = _select_tensor(tile_op, f"src@{offset}", dtype, cal_size)
        dst_chunk = _select_tensor(tile_op, f"dst@{offset}", dtype, cal_size)
        mask_chunk = _select_tensor(tile_op, f"mask@{offset}", reinterpret_dtype, cal_size)
        mask_half = _select_tensor(tile_op, "mask_half", DType.FP16, cal_size)
        mask_bits = _select_tensor(tile_op, "mask_bits", DType.UINT8, math.ceil(cal_size / 8))

        cce_list.extend(_select_mask(tile_op, cal_size))
        cast_attrs = {
            "overload": "mask",
            "is_set_mask": False,
            "round_mode": "CAST_ODD" if reinterpret_dtype is DType.FP32 else "CAST_NONE",
            "repeat_time": 1,
        }
        if reinterpret_dtype is DType.FP32:
            cast_attrs.update({"dst_repeat_stride": 4, "src_repeat_stride": 8})
        elif reinterpret_dtype is DType.UINT8:
            cast_attrs.update({"dst_repeat_stride": 8, "src_repeat_stride": 4})
        cce_list.extend(
            _select_lower(
                tile_op,
                TileOpCode.CAST,
                inputs=[mask_chunk],
                outputs=[mask_half],
                attrs=cast_attrs,
                version=1,
            ).cce_list
        )
        cce_list.extend(_select_barrier(tile_op))
        cce_list.extend(
            _select_lower(
                tile_op,
                TileOpCode.COMPARE_SCALAR,
                inputs=[mask_half],
                outputs=[mask_bits],
                attrs={
                    "compare_mode": "NE" if reverse else "EQ",
                    "scalar": 0.0,
                    "repeat_time": math.ceil(cal_size / 128),
                },
                version=1,
            ).cce_list
        )
        cce_list.extend(_select_barrier(tile_op))
        cce_list.extend(
            _select_lower(
                tile_op,
                TileOpCode.SELECT,
                inputs=[mask_bits, src_chunk],
                outputs=[dst_chunk],
                attrs={"repeat_time": 1, "sel_mode": "VSEL_TENSOR_SCALAR_MODE"},
                version=1,
            ).cce_list
        )
        cce_list.extend(_select_barrier(tile_op))
        offset += cal_size

    cce_list.extend(_select_lower(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(_select_lower(tile_op, TileOpCode.RESET_MASK).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_select_with_bytes_mask(
    tile_op: TileOpEntity,
    *,
    src: TileEntity,
    mask_tensor: TileEntity,
    dst: TileEntity,
    scalar_value_arg: float,
    reverse: bool,
    first_axis: int,
    src_last_axis: int,
    mask_last_axis: int,
    builder=None,
) -> TileOpLatency:
    """Lower dav_c310 ``SelectWithBytesMaskPerAxisImpl`` as one nested VF."""

    if builder is None:
        builder = VfSegmentBuilder()
    require_ub_operands([src, mask_tensor, dst], "SelectWithBytesMask")
    dtype = src.data_type_str
    mask_dtype = mask_tensor.data_type_str
    if dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("A5 SelectWithBytesMask supports FP16/FP32 values")
    if mask_dtype.size not in {1, 2, 4}:
        raise NotImplementedError("A5 SelectWithBytesMask supports 1/2/4-byte masks")
    count = first_axis * src_last_axis
    repeat_stride, repeat_times = repeat_geometry(tile_op, src_last_axis, dtype)
    src_mem = indexed_tensor_value(src, f"first_axis * {src_last_axis} + last_axis * {repeat_stride}", builder=builder)
    mask_mem = indexed_tensor_value(mask_tensor, f"first_axis * {mask_last_axis} + last_axis * {repeat_stride}", builder=builder)
    dst_mem = indexed_tensor_value(dst, f"first_axis * {src_last_axis} + last_axis * {repeat_stride}", builder=builder)

    src0_reg = reg_value(dtype, "src0_reg", builder=builder)
    src1_reg = reg_value(dtype, "src1_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    mask_reg0 = reg_value(mask_dtype, "mask_reg0", builder=builder)
    mask_reg1 = reg_value(mask_dtype, "mask_reg1", builder=builder)
    active = mask_value(dtype, "active_mask", builder=builder)
    select_mask = mask_value(dtype, "select_mask", builder=builder)
    select_mask1 = mask_value(dtype, "select_mask1", builder=builder)
    unpacked_mask = mask_value(dtype, "unpacked_mask", builder=builder)
    sreg = scalar_value("src_last_axis", value=src_last_axis, builder=builder)
    scalar_arg = scalar_value("src1", dtype=dtype, value=scalar_value_arg, builder=builder)

    prefix = [lower_source_instruction(
        "Reg::Duplicate", "VBR", src=[scalar_arg], dst=[src1_reg], inst=VInst.VBR,
        config={"dtype": dtype.name, "mask_merge_mode": "IMPLICIT_ALL"},
    )]
    inner = [
        lower_reg_update_mask(active, sreg, dtype),
        lower_reg_load_align(src0_reg, src_mem),
    ]
    if dtype is DType.FP16 and mask_dtype.size == 1:
        inner.append(lower_reg_load_align(mask_reg0, mask_mem, load_dist="DIST_UNPACK_B8"))
    elif dtype is DType.FP16 and mask_dtype.size == 4:
        inner.extend([
            lower_reg_load_align(mask_reg0, mask_mem),
            lower_reg_load_align(mask_reg1, mask_mem),
            lower_reg_mask_un_pack(unpacked_mask, active),
            lower_reg_compare_scalar(
                select_mask, mask_reg0, scalar_value("mask_zero", dtype=mask_dtype, value=0, builder=builder),
                unpacked_mask, mask_dtype, mode="NE" if reverse else "EQ",
            ),
            lower_reg_compare_scalar(
                select_mask1, mask_reg1, scalar_value("mask_zero", dtype=mask_dtype, value=0, builder=builder),
                unpacked_mask, mask_dtype, mode="NE" if reverse else "EQ",
            ),
            lower_reg_mask_de_interleave(
                select_mask, select_mask1, select_mask, select_mask1, dtype
            ),
        ])
    elif dtype is DType.FP32 and mask_dtype.size == 1:
        inner.append(lower_reg_load_align(mask_reg0, mask_mem, load_dist="DIST_UNPACK4_B8"))
    elif dtype is DType.FP32 and mask_dtype.size == 2:
        inner.append(lower_reg_load_align(mask_reg0, mask_mem, load_dist="DIST_UNPACK_B16"))
    else:
        inner.append(lower_reg_load_align(mask_reg0, mask_mem))
    if not (dtype is DType.FP16 and mask_dtype.size == 4):
        inner.append(lower_reg_compare_scalar(
            select_mask,
            mask_reg0,
            scalar_value("mask_zero", dtype=mask_dtype, value=0, builder=builder),
            active,
            mask_dtype,
            mode="NE" if reverse else "EQ",
        ))
    inner.extend([
        lower_reg_select(dst_reg, src0_reg, src1_reg, select_mask, dtype),
        lower_reg_store_align(dst_mem, dst_reg, active),
    ])
    nested = VfLoopEntity(
        count=first_axis,
        unroll=1,
        name="first_axis",
        body=[lower_source_instruction("SelectWithBytesMask", "MOV",
              src=[scalar_value("row_length", value=src_last_axis, builder=builder)], dst=[sreg],
              reason="scalar_mask_count_reset"),
              VfLoopEntity(count=repeat_times, unroll=1, name="last_axis", body=inner)],
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="SelectWithBytesMask",
        source_impl="SelectWithBytesMaskPerAxisImpl",
        terminal=VInst.VSEL,
        dtype=dtype,
        count=count,
        repeat=first_axis * repeat_times,
        repeat_stride=repeat_stride,
        body=[*prefix, nested],
        config={
            "reverse": reverse,
            "first_axis": first_axis,
            "src_last_axis": src_last_axis,
            "mask_last_axis": mask_last_axis,
            "mask_dtype": mask_dtype.name,
        },
        builder=builder,
    )


def _positive_int(tile_op: TileOpEntity, name: str) -> int:
    """处理 `_positive_int` 的职责。"""
    value = tile_op.attrs.get(name)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"SelectWithBytesMask {name} must be a positive int")
    return value


def _tensor_elements(tensor: TileEntity) -> int:
    """处理 `_tensor_elements` 的职责。"""
    return int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1


def _select_tensor(tile_op: TileOpEntity, name: str, dtype: DType, count: int) -> TileEntity:
    """处理 `_select_tensor` 的职责。"""
    return TileEntity(f"{tile_op.magic}:{name}", dtype, MemLoc.UB, [count])


def _select_lower(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    *,
    inputs: list[TileEntity] | None = None,
    outputs: list[TileEntity] | None = None,
    attrs: dict | None = None,
    version: int | None = None,
) -> TileOpLatency:
    """处理 `_select_lower` 的职责。"""
    child = TileOpEntity(
        magic=f"{tile_op.magic}:{opcode.value}",
        opcode=opcode,
        i_operand=inputs or [],
        o_operand=outputs or [],
        context=tile_op.context,
        attrs=attrs or {},
    )
    return tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=version)


def _select_mask(tile_op: TileOpEntity, count: int) -> list:
    """处理 `_select_mask` 的职责。"""
    return _select_lower(
        tile_op,
        TileOpCode.SET_VECTOR_MASK,
        attrs={"cce_args": [0, count]},
    ).cce_list


def _select_barrier(tile_op: TileOpEntity) -> list:
    """处理 `_select_barrier` 的职责。"""
    return _select_lower(
        tile_op,
        TileOpCode.PIPE_BARRIER,
        attrs={"pipe": CcePipe.PIPE_V},
    ).cce_list


__all__ = ["ascend_c_api_select_with_bytes_mask"]
