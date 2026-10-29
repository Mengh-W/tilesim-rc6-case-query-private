# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""dav_c310 lowering for the Ascend C vector ``Copy`` API."""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import element_count, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_load_align,
    lower_reg_local_mem_bar,
    lower_reg_store_align,
    lower_source_instruction,
    mask_value,
    reg_value,
    repeat_geometry,
    require_matching_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.frontend.ir.mir.core import Value
from core.frontend.ir.vf.vf_ir import VfInstOp, VfLoopOp

_COPY_DTYPES = {
    DType.FP8,
    DType.INT8,
    DType.UINT8,
    DType.FP16,
    DType.BF16,
    DType.INT16,
    DType.FP32,
    DType.INT32,
    DType.INT64,
    DType.UINT64,
}


@tile_op_handler(TileOpCode.COPY, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A5])
def ascend_c_api_copy(tile_op: TileOpEntity) -> TileOpLatency:
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Copy requires one input and one output tensor")
    dtype = require_dtype(tile_op, _COPY_DTYPES)
    require_matching_ub_operands([*tile_op.i_operand, *tile_op.o_operand], dtype, "Copy")
    overload = tile_op.attrs.get("overload", "count")
    if overload == "count":
        return _lower_count_copy(tile_op, dtype)
    if overload in {"mask", "mask_count", "mask_bit"}:
        return _lower_level0_copy(tile_op, dtype, overload)
    raise NotImplementedError(f"A5 Copy overload {overload!r} is not modeled")


def _lower_count_copy(tile_op: TileOpEntity, dtype: DType) -> TileOpLatency:
    count = element_count(tile_op)
    repeat_stride, repeat_time = repeat_geometry(tile_op, count, dtype)
    src_mem = tensor_value(tile_op.i_operand[0])
    dst_mem = tensor_value(tile_op.o_operand[0])
    register_dtype = DType.INT32 if dtype.size == 8 else dtype
    src_reg = reg_value(register_dtype, "src_reg")
    mask = mask_value(register_dtype)
    remaining = scalar_value("sreg", value=count * (2 if dtype.size == 8 else 1))
    body = [
        _lower_update_mask(mask, remaining, register_dtype),
        lower_reg_load_align(src_reg, src_mem),
        lower_reg_store_align(dst_mem, src_reg, mask),
    ]
    return evaluate_structured_segment(
        tile_op,
        api_name="Copy",
        source_impl="CopyImpl",
        terminal=VInst.VSTS,
        dtype=dtype,
        count=count,
        repeat=repeat_time,
        repeat_stride=repeat_stride,
        body=[VfLoopOp(count=repeat_time, unroll=1, body=body, name="CopyImpl_repeat")],
        config={"b64_reinterpret_as_b32": dtype.size == 8},
    )


def _lower_level0_copy(
    tile_op: TileOpEntity, dtype: DType, overload: str
) -> TileOpLatency:
    if dtype.size not in {2, 4}:
        raise NotImplementedError("A5 Copy mask overload supports only B16/B32 source types")
    repeat_time = _positive_int(tile_op, "repeat_time", 1)
    count = element_count(tile_op)
    src_mem = tensor_value(tile_op.i_operand[0])
    dst_mem = tensor_value(tile_op.o_operand[0])
    src_reg = reg_value(dtype, "src_reg")
    mask = mask_value(dtype)
    barrier_token = reg_value(DType.INT32, "store_to_load_barrier", reg_kind="BarrierToken")
    if tile_op.attrs.get("counter_mode", False):
        return _lower_counter_mode_copy(
            tile_op, dtype, count, repeat_time, src_mem, dst_mem, src_reg, mask, barrier_token
        )
    prefix = [_lower_level0_mask(mask, overload, dtype)]
    body = [
        lower_reg_local_mem_bar(
            "VEC_STORE", "VEC_LOAD", dependencies=[src_mem, dst_mem], tokens=[barrier_token]
        ),
        lower_reg_load_align(
            src_reg,
            src_mem,
            mask=mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=_non_negative_int(tile_op, "src_stride", 1),
            dependencies=[barrier_token],
        ),
        lower_reg_store_align(
            dst_mem,
            src_reg,
            mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=_non_negative_int(tile_op, "dst_stride", 1),
        ),
    ]
    repeat_stride, _ = repeat_geometry(tile_op, count, dtype)
    return evaluate_structured_segment(
        tile_op,
        api_name="Copy",
        source_impl="VecCopyLevel0VFImpl",
        terminal=VInst.VSTS,
        dtype=dtype,
        count=count,
        repeat=repeat_time,
        repeat_stride=repeat_stride,
        body=[*prefix, VfLoopOp(count=repeat_time, unroll=1, body=body, name="CopyLevel0_repeat")],
        config={
            "has_barrier": True,
            "mask_mode": "bit" if overload == "mask_bit" else "count",
            "src_repeat_size": _non_negative_int(tile_op, "src_repeat_size", 1),
            "dst_repeat_size": _non_negative_int(tile_op, "dst_repeat_size", 1),
        },
    )


def _lower_counter_mode_copy(
    tile_op: TileOpEntity,
    dtype: DType,
    count: int,
    repeat_time: int,
    src_mem: Value,
    dst_mem: Value,
    src_reg: Value,
    mask: Value,
    barrier_token: Value,
) -> TileOpLatency:
    block_count = (count * dtype.size + 31) // 32
    inner_repeat_count = (block_count + 7) // 8 + 1
    src_stride = _non_negative_int(tile_op, "src_stride", 1)
    dst_stride = _non_negative_int(tile_op, "dst_stride", 1)
    remaining = scalar_value("sreg", value=count)
    inner_body = [
        _lower_update_mask(mask, remaining, dtype),
        lower_reg_local_mem_bar(
            "VEC_STORE", "VEC_LOAD", dependencies=[src_mem, dst_mem], tokens=[barrier_token]
        ),
        lower_reg_load_align(
            src_reg,
            src_mem,
            mask=mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=src_stride,
            post_update_stride=src_stride * 8,
            dependencies=[barrier_token],
        ),
        lower_reg_store_align(
            dst_mem,
            src_reg,
            mask,
            data_copy_mode="DATA_BLOCK_COPY",
            block_stride=dst_stride,
            post_update_stride=dst_stride * 8,
        ),
    ]
    repeat_stride, _ = repeat_geometry(tile_op, count, dtype)
    inner = VfLoopOp(
        count=inner_repeat_count, unroll=1, body=inner_body, name="CopyLevel0_inner_repeat"
    )
    outer = VfLoopOp(
        count=repeat_time, unroll=1, body=[inner], name="CopyLevel0_outer_repeat"
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="Copy",
        source_impl="VecCopyLevel0VFImpl",
        terminal=VInst.VSTS,
        dtype=dtype,
        count=count,
        repeat=repeat_time * inner_repeat_count,
        repeat_stride=repeat_stride,
        body=[outer],
        config={
            "has_barrier": True,
            "counter_mode": True,
            "inner_repeat_count": inner_repeat_count,
            "src_repeat_stride": src_stride * 8,
            "dst_repeat_stride": dst_stride * 8,
        },
    )


def _lower_update_mask(mask: Value, remaining: Value, dtype: DType) -> VfInstOp:
    source_op = {1: "PLT_B8", 2: "PLT_B16", 4: "PLT_B32"}[dtype.size]
    return lower_source_instruction(
        "Reg::UpdateMask",
        source_op,
        src=[remaining],
        dst=[mask, remaining],
        config={"updates_scalar": True},
        reason="predicate_instruction_not_supported_by_vfsimulator",
    )


def _lower_level0_mask(mask: Value, overload: str, dtype: DType) -> VfInstOp:
    return lower_source_instruction(
        "Copy",
        "VecMicroGetMaskReg",
        dst=[mask],
        config={"mask_mode": "bit" if overload == "mask_bit" else "count", "dtype": dtype.name},
        reason="mask_materialization_not_supported_by_vfsimulator",
    )


def _positive_int(tile_op: TileOpEntity, name: str, default: int) -> int:
    value = tile_op.attrs.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"A5 Copy {name} must be a positive int")
    return value


def _non_negative_int(tile_op: TileOpEntity, name: str, default: int) -> int:
    value = tile_op.attrs.get(name, default)
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"A5 Copy {name} must be a non-negative int")
    return value


__all__ = ["ascend_c_api_copy"]
