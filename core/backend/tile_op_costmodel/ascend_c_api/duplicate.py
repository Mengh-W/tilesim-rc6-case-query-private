# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_count_mode, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_continuous_duplicate,
    require_matching_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import lower_source_instruction
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(TileOpCode.DUPLICATE, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_duplicate(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_duplicate` 的职责。"""
    builder = VfSegmentBuilder()
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        overload = tile_op.attrs.get("overload", "count")
        if overload in {"mask", "mask_array", "mask_scalar"}:
            repeat = tile_op.attrs.get("repeat_time", 1)
            if not isinstance(repeat, int) or isinstance(repeat, bool):
                raise NotImplementedError("duplicate: unresolved or unpriced A5 workload; structural DSL only")
            return _lower_a5_mask_duplicate(tile_op, builder=builder)
        count = tile_op.attrs.get("count")
        if count is not None and not isinstance(count, int):
            raise NotImplementedError("duplicate: unresolved or unpriced A5 workload; structural DSL only")
        return lower_continuous_duplicate(
            tile_op,
            supported={
                DType.BOOL,
                DType.UINT8,
                DType.INT8,
                DType.INT16,
                DType.BF16,
                DType.INT32,
                DType.FP16,
                DType.FP32,
                DType.INT64,
                DType.UINT64,
            },
        )
    return lower_count_mode(
        tile_op,
        VInst.VECTOR_DUP,
        supported={DType.FP16, DType.FP32, DType.INT32},
        operand_kind="duplicate",
        wrapper_mask=True,
    )


def _lower_a5_mask_duplicate(tile_op: TileOpEntity, *, builder=None) -> TileOpLatency:
    """Preserve the dav_c310 level-0 duplicate branch whose template body is unavailable."""

    if builder is None:
        builder = VfSegmentBuilder()
    if tile_op.i_operand or len(tile_op.o_operand) != 1:
        raise ValueError("A5 Duplicate mask overload requires no input and one output")
    if "scalar" not in tile_op.attrs:
        raise ValueError("A5 Duplicate mask overload requires attrs['scalar']")
    dtype = require_dtype(
        tile_op, {DType.INT16, DType.BF16, DType.INT32, DType.FP16, DType.FP32}
    )
    require_matching_ub_operands(tile_op.o_operand, dtype, "Duplicate")
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or isinstance(repeat, bool) or not 0 <= repeat <= 255:
        raise ValueError("A5 Duplicate repeat_time must be an int in [0, 255]")
    mask = tile_op.attrs.get("mask", 256 // dtype.size)
    if not isinstance(mask, int) and not (
        isinstance(mask, (list, tuple)) and len(mask) == 2
    ):
        raise TypeError("A5 Duplicate mask must be int or a two-item sequence")
    dst = tensor_value(tile_op.o_operand[0], dtype, "dst", builder=builder)
    scalar = scalar_value("scalar", dtype=dtype, value=tile_op.attrs["scalar"], builder=builder)
    body = [
        lower_source_instruction(
            "Duplicate",
            "VecDupLevel0Template",
            src=[scalar],
            dst=[dst],
            config={
                "mask": mask,
                "is_bit_mask": isinstance(mask, (list, tuple)),
                "is_set_mask": bool(tile_op.attrs.get("is_set_mask", True)),
                "dst_block_stride": tile_op.attrs.get("dst_block_stride", 1),
                "dst_repeat_stride": tile_op.attrs.get("dst_repeat_stride", 8),
            },
            reason="VecDupLevel0Template_body_is_not_present_in_the_source_snapshot",
        )
    ]
    repeat_stride = 256 // dtype.size
    return evaluate_structured_segment(
        tile_op,
        api_name="Duplicate",
        source_impl="VecDupLevel0Template",
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=repeat * repeat_stride,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={"overload": "mask", "structure_only": True},
        builder=builder,
    )


__all__ = ["ascend_c_api_duplicate"]
