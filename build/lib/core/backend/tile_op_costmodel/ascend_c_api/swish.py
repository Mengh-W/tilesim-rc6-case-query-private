# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from .reg_api.continuous import indexed_tensor_value
from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import require_dtype
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_adds,
    lower_reg_div,
    lower_reg_exp,
    lower_reg_load_align,
    lower_reg_muls,
    lower_reg_store_align,
    lower_reg_update_mask,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
)
from core.backend.tile_op_costmodel.entity import TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(TileOpCode.SWISH, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_swish(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    dtype = require_dtype(tile_op, {DType.FP16, DType.FP32})
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("Swish requires exactly one src and one dst")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if src.buffer_type is not MemLoc.UB or dst.buffer_type is not MemLoc.UB:
        raise ValueError("Swish only supports UB tensors on A2/A3")
    if src.data_type_str is not dst.data_type_str:
        raise ValueError("Swish src/dst dtype must match")
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_swish(tile_op, dtype, builder=builder)
    count = tile_op.attrs.get("data_size")
    scalar_value = tile_op.attrs.get("scalar_value")
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("Swish data_size must be a positive int")
    if not isinstance(scalar_value, (int, float)) or isinstance(scalar_value, bool):
        raise TypeError("Swish scalar_value must be numeric")

    cce_list = []
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_MASK_COUNT,
                                    inputs=[src], outputs=[dst], attrs={}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_VECTOR_MASK,
                                    inputs=[src], outputs=[dst], attrs={"cce_args": [0, count]}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.MULS, inputs=[src], outputs=[dst],
                                    attrs={"count": count, "scalar": -float(scalar_value),
                                           "is_set_mask": False}))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.EXP, inputs=[dst], outputs=[dst],
                                    attrs={"overload": "mask", "repeat_time": 1,
                                           "is_set_mask": False}, version=1))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.ADDS, inputs=[dst], outputs=[dst],
                                    attrs={"count": count, "scalar": 1.0, "is_set_mask": False}))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.DIV, inputs=[src, dst], outputs=[dst],
                                    attrs={"overload": "mask", "repeat_time": 1,
                                           "is_set_mask": False}))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_MASK_NORM,
                                    inputs=[src], outputs=[dst], attrs={}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.RESET_MASK,
                                    inputs=[src], outputs=[dst], attrs={}))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_swish(tile_op: TileOpEntity, dtype: DType, *, builder=None) -> TileOpLatency:
    """Lower dav_c310 ``SwishComputeVF`` in source order."""

    if builder is None:
        builder = VfSegmentBuilder()
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    require_ub_operands([src, dst], "Swish")
    count = tile_op.attrs.get("data_size", tile_op.attrs.get("count"))
    if count is None:
        count = int(math.prod(dst.shape)) if dst.shape else 1
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("A5 Swish data_size must be a positive int")
    if count > math.prod(src.shape) or count > math.prod(dst.shape):
        raise ValueError("A5 Swish data_size exceeds src or dst size")
    scalar = tile_op.attrs.get("scalar_value")
    if not isinstance(scalar, (int, float)) or isinstance(scalar, bool):
        raise TypeError("A5 Swish scalar_value must be numeric")

    repeat_stride, repeat_times = repeat_geometry(tile_op, count, dtype)
    src_mem = indexed_tensor_value(src, f"SwishComputeVF_repeat * {repeat_stride}", builder=builder)
    dst_mem = indexed_tensor_value(dst, f"SwishComputeVF_repeat * {repeat_stride}", builder=builder)
    src_reg = reg_value(dtype, "src_reg", builder=builder)
    tmp_reg = reg_value(dtype, "tmp_reg", builder=builder)
    dst_reg = reg_value(dtype, "dst_reg", builder=builder)
    preg = mask_value(dtype, "preg", builder=builder)
    count_reg = scalar_value("count", value=count, builder=builder)
    neg_scalar = scalar_value("neg_scalar", dtype=dtype, value=-float(scalar), builder=builder)
    one = scalar_value("one", dtype=dtype, value=1.0, builder=builder)
    body = [
        lower_reg_update_mask(preg, count_reg, dtype),
        lower_reg_load_align(src_reg, src_mem),
        lower_reg_muls(tmp_reg, src_reg, neg_scalar, preg, dtype),
        lower_reg_exp(tmp_reg, tmp_reg, preg, dtype),
        lower_reg_adds(tmp_reg, tmp_reg, one, preg, dtype),
        lower_reg_div(dst_reg, src_reg, tmp_reg, preg, dtype),
        lower_reg_store_align(dst_mem, dst_reg, preg),
    ]
    return evaluate_structured_segment(
        tile_op,
        api_name="Swish",
        source_impl="SwishComputeVF",
        terminal=VInst.VEXP,
        dtype=dtype,
        count=count,
        repeat=repeat_times,
        repeat_stride=repeat_stride,
        body=[VfLoopEntity(count=repeat_times, unroll=1, body=body, name="SwishComputeVF_repeat")],
        builder=builder,
    )


def _pipe_v(tile_op, src, dst):
    """处理 `_pipe_v` 的职责。"""
    return lower_api_child(tile_op, TileOpCode.PIPE_BARRIER, inputs=[src], outputs=[dst],
                           attrs={"pipe": CcePipe.PIPE_V})


__all__ = ["ascend_c_api_swish"]
