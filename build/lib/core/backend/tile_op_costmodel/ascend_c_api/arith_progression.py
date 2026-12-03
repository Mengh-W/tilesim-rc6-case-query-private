# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_add,
    lower_reg_adds,
    lower_reg_arange,
    lower_reg_create_mask,
    lower_reg_duplicate,
    lower_reg_muls,
    lower_reg_store_align,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    require_ub_operands,
    scalar_value,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import lower_source_instruction
from core.backend.tile_op_costmodel.entity import CceInst, TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from .reg_api.continuous import indexed_tensor_value
from core.arch.names import ArchFamily
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CceHardEvent, CcePipe, VInst
from core.backend.vf_costmodel.entity import VfInstEntity, VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

_ONE_BLK_BYTES = 32
_ONE_REPEAT_BYTES = 256
_DEFAULT_BLK_NUM = 8  # blocks covered by one full repeat


@tile_op_handler(TileOpCode.ARITH_PROGRESSION, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_arith_progression(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_arith_progression` 的职责。"""
    builder = VfSegmentBuilder()
    if not tile_op.o_operand:
        raise ValueError("ArithProgression requires one dst output")
    dst = tile_op.o_operand[0]
    dtype = dst.data_type_str
    if not isinstance(dtype, DType):
        raise TypeError("ArithProgression dst dtype must be DType")
    arch = getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3)
    supported = (
        {DType.INT16, DType.INT32, DType.FP16, DType.FP32, DType.INT64}
        if arch is ArchFamily.A5
        else {DType.INT16, DType.INT32, DType.FP16, DType.FP32}
    )
    if dtype not in supported:
        raise NotImplementedError(f"ArithProgression is not modeled for {dtype.name} on {arch.value}")

    count = tile_op.attrs.get("count")
    if count is None:
        shape = list(dst.shape) if dst.shape else []
        if len(shape) != 1:
            raise ValueError("ArithProgression requires attrs['count'] or a 1-D dst shape")
        count = int(shape[0])
    if not isinstance(count, int) or isinstance(count, bool) or count < 0:
        raise ValueError("ArithProgression count must be a non-negative int")
    common_diff = tile_op.attrs.get("common_diff", 1)
    if common_diff is None:
        common_diff = 1
    if isinstance(common_diff, (int, float)) and common_diff < 0:
        raise ValueError("A5 ArithProgression common_diff must be non-negative")
    if arch is ArchFamily.A5:
        return _lower_a5_arith_progression(tile_op, dst, dtype, count, common_diff, builder=builder)

    block_num = _ONE_BLK_BYTES // dtype.size
    repeat_num = _ONE_REPEAT_BYTES // dtype.size
    cce_list: list[CceInst] = []

    if count <= block_num:
        # Scalar-only branch: SetFlag/WaitFlag<HardEvent::V_S>, scalar loop,
        # then SetFlag/WaitFlag<HardEvent::S_V>.
        cce_list.append(_event(CceHardEvent.V_S, set_flag=True))
        cce_list.append(_event(CceHardEvent.V_S, set_flag=False))
        cce_list.append(_event(CceHardEvent.S_V, set_flag=True))
        cce_list.append(_event(CceHardEvent.S_V, set_flag=False))
        return evaluate_cce_latency(tile_op, cce_list)

    # GetBaseArithProgression writes the first BLOCK_NUM values on the scalar
    # pipe, then one S -> V fence pair before the vector broadcasts read them:
    # SetFlag<HardEvent::S_V>(eventId); WaitFlag<HardEvent::S_V>(eventId).
    cce_list.append(_event(CceHardEvent.S_V, set_flag=True))
    cce_list.append(_event(CceHardEvent.S_V, set_flag=False))

    if count > repeat_num:
        block_mask = (1 << block_num) - 1
        cce_list.extend(_set_vector_mask(tile_op, block_mask))
        cce_list.extend(_pipe_barrier(tile_op))
        for index in range(_DEFAULT_BLK_NUM - 1):
            cce_list.extend(_adds(
                tile_op, dtype,
                _offset(dst, (index + 1) * block_num),
                _offset(dst, index * block_num),
                _scale(common_diff, block_num),
                mask_len=block_mask,
                repeat=1,
                src_repeat_stride=1,
            ))
            cce_list.extend(_pipe_barrier(tile_op))
        repeat = count // repeat_num
        tail = count % repeat_num
        cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
        cce_list.extend(_pipe_barrier(tile_op))
        for index in range(repeat - 1):
            cce_list.extend(_adds(
                tile_op, dtype,
                _offset(dst, (index + 1) * repeat_num),
                _offset(dst, index * repeat_num),
                _scale(common_diff, repeat_num),
                mask_len=None,
                repeat=1,
                src_repeat_stride=8,
            ))
            cce_list.extend(_pipe_barrier(tile_op))
        if tail > 0:
            tail_aligned = _align(tail, block_num)
            cce_list.extend(_set_vector_mask_len(tile_op, tail_aligned))
            cce_list.extend(_pipe_barrier(tile_op))
            cce_list.extend(_adds(
                tile_op, dtype,
                _offset(dst, repeat * repeat_num),
                _offset(dst, (repeat - 1) * repeat_num),
                _scale(common_diff, repeat_num),
                mask_len=None,
                repeat=1,
                src_repeat_stride=8,
            ))
            cce_list.extend(_pipe_barrier(tile_op))
    else:
        count_aligned = _align(count, block_num)
        repeat = count_aligned // block_num
        block_mask = (1 << block_num) - 1
        cce_list.extend(_set_vector_mask(tile_op, block_mask))
        cce_list.extend(_pipe_barrier(tile_op))
        for index in range(repeat - 1):
            cce_list.extend(_adds(
                tile_op, dtype,
                _offset(dst, (index + 1) * block_num),
                _offset(dst, index * block_num),
                _scale(common_diff, block_num),
                mask_len=block_mask,
                repeat=1,
                src_repeat_stride=1,
            ))
            cce_list.extend(_pipe_barrier(tile_op))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_arith_progression(
    tile_op: TileOpEntity,
    dst: TileEntity,
    dtype: DType,
    count: int,
    common_diff,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower dav_c310 ``VfCallArithProgression`` from its complete Reg body."""

    if builder is None:
        builder = VfSegmentBuilder()
    require_ub_operands([dst], "ArithProgression")
    first_value = tile_op.attrs.get("first_value", 0)
    repeat_stride = (2 if dtype.size == 8 else 1) * 256 // dtype.size
    repeat = (count + repeat_stride - 1) // repeat_stride
    dst_mem = indexed_tensor_value(dst, f"VfCallArithProgression_repeat * {repeat_stride}", dtype, "dst", builder=builder)
    if dtype.size == 8:
        body = [
            lower_source_instruction(
                "ArithProgression",
                "VfCallArithProgression<RegTraitNumTwo>",
                dst=[dst_mem],
                config={"first_value": first_value, "diff_value": common_diff},
                reason="b64_arange_and_arithmetic_helpers_are_not_supported_by_vfsimulator",
            )
        ]
        return evaluate_structured_segment(
            tile_op,
            api_name="ArithProgression",
            source_impl="VfCallArithProgression",
            terminal=VInst.VPLACEHOLDER,
            dtype=dtype,
            count=count,
            repeat=repeat,
            repeat_stride=repeat_stride,
            body=body,
            config={"reg_trait": "RegTraitNumTwo", "structure_only": True},
            builder=builder,
        )

    tmp_reg = reg_value(dtype, "tmp_reg", builder=builder)
    step_reg = reg_value(dtype, "step_reg", builder=builder)
    full_mask = mask_value(dtype, "full_mask", builder=builder)
    # GetBaseArithProgression creates its own all-byte predicate.  It is
    # distinct from the dtype-width predicate used by the recurrence below.
    base_mask = mask_value(DType.UINT8, "base_mask", builder=builder)
    active_mask = mask_value(dtype, "active_mask", builder=builder)
    zero = scalar_value("zero", dtype=dtype, value=0, builder=builder)
    first = scalar_value("first_value", dtype=dtype, value=first_value, builder=builder)
    diff = scalar_value("diff_value", dtype=dtype, value=common_diff, builder=builder)
    step = scalar_value("step", dtype=dtype, value=repeat_stride, builder=builder)
    remaining = scalar_value("count", value=count, builder=builder)
    step_broadcast = (
        VfInstEntity(VInst.VBR.mnemonic, src=[value.value_id for value in [step]], dst=[value.value_id for value in [step_reg]],
                 attrs={"source_api": "Reg::Duplicate", "source_op": "VBR"})
        if dtype in {DType.FP16, DType.FP32}
        else lower_reg_duplicate(step_reg, step, None, dtype, source_kind="scalar")
    )
    prefix = [
        lower_reg_create_mask(full_mask, dtype),
        lower_reg_create_mask(base_mask, DType.UINT8),
        lower_reg_arange(tmp_reg, zero, dtype),
        lower_reg_muls(tmp_reg, tmp_reg, diff, base_mask, dtype),
        lower_reg_adds(tmp_reg, tmp_reg, first, base_mask, dtype),
        step_broadcast,
        lower_reg_muls(step_reg, step_reg, diff, full_mask, dtype),
    ]
    loop = VfLoopEntity(
        count=repeat,
        unroll=1,
        name="VfCallArithProgression_repeat",
        body=[
            lower_reg_update_mask(active_mask, remaining, dtype),
            lower_reg_store_align(dst_mem, tmp_reg, active_mask),
            lower_reg_add(tmp_reg, tmp_reg, step_reg, full_mask, dtype),
        ],
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="ArithProgression",
        source_impl="VfCallArithProgression",
        terminal=VInst.VADD,
        dtype=dtype,
        count=count,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=[*prefix, loop],
        config={
            "reg_trait": "RegTraitNumOne",
            "first_value": first_value,
            "diff_value": common_diff,
        },
        builder=builder,
    )


def _adds(
    tile_op: TileOpEntity,
    dtype: DType,
    dst: TileEntity,
    src: TileEntity,
    scalar,
    *,
    mask_len: int | None,
    repeat: int,
    src_repeat_stride: int,
) -> list[CceInst]:
    """处理 `_adds` 的职责。"""

    attrs = {
        "scalar": scalar,
        "repeat_time": repeat,
        "is_set_mask": False,
        "dst_block_stride": 1,
        "src_block_stride": 1,
        "dst_repeat_stride": src_repeat_stride,
        "src_repeat_stride": src_repeat_stride,
    }
    if mask_len is not None:
        attrs["mask"] = mask_len
    return lower_api_child(
        tile_op,
        TileOpCode.ADDS,
        inputs=[src],
        outputs=[dst],
        attrs=attrs,
    )


def _set_vector_mask(tile_op: TileOpEntity, mask: int) -> list[CceInst]:
    """设置vector mask相关内容。"""
    return lower_child(
        tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [0, mask]}
    ).cce_list


def _set_vector_mask_len(tile_op: TileOpEntity, length: int, dtype: DType | None = None) -> list[CceInst]:
    """设置vector mask len相关内容。"""

    resolved_dtype = dtype or _dst_dtype(tile_op)
    return lower_child(
        tile_op,
        TileOpCode.SET_MASK,
        attrs={"len": length, "dtype": resolved_dtype},
    ).cce_list


def _dst_dtype(tile_op: TileOpEntity) -> DType:
    """处理 `_dst_dtype` 的职责。"""
    dtype = tile_op.o_operand[0].data_type_str if tile_op.o_operand else None
    if not isinstance(dtype, DType):
        raise TypeError("ArithProgression dst dtype must be DType to use the len mask overload")
    return dtype


def _pipe_barrier(tile_op: TileOpEntity) -> list[CceInst]:
    """处理 `_pipe_barrier` 的职责。"""
    return lower_child(
        tile_op, TileOpCode.PIPE_BARRIER, attrs={"pipe": CcePipe.PIPE_V}
    ).cce_list


def _event(event: CceHardEvent, *, set_flag: bool) -> CceInst:
    """处理 `_event` 的职责。"""
    inst = VInst.SET_FLAG if set_flag else VInst.WAIT_FLAG
    return CceInst(inst, args={"cce_args": [event.value]})


def _offset(base: TileEntity, offset: int) -> TileEntity:
    """处理 `_offset` 的职责。"""
    shape = list(base.shape) if base.shape else []
    return TileEntity(f"{base.magic}@{offset}", base.data_type_str, base.buffer_type, shape)


def _scale(common_diff, factor: int):
    """处理 `_scale` 的职责。"""
    if isinstance(common_diff, (int, float)):
        return common_diff * factor
    return common_diff


def _align(value: int, alignment: int) -> int:
    """处理 `_align` 的职责。"""
    return (value + alignment - 1) // alignment * alignment


__all__ = ["ascend_c_api_arith_progression"]
