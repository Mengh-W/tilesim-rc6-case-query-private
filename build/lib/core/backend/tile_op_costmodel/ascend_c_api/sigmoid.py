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
    lower_reg_cast,
    lower_reg_div,
    lower_reg_duplicate,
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
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


@tile_op_handler(TileOpCode.SIGMOID, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_sigmoid(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_sigmoid` 的职责。"""
    builder = VfSegmentBuilder()
    dtype = require_dtype(tile_op, {DType.FP16, DType.FP32})
    if len(tile_op.i_operand) not in {1, 2} or len(tile_op.o_operand) != 1:
        raise ValueError("Sigmoid requires src, optional workspace, and one dst")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_sigmoid(tile_op, src, dst, builder=builder)
    if src.buffer_type is not MemLoc.UB or dst.buffer_type is not MemLoc.UB:
        raise ValueError("Sigmoid only supports UB src/dst on A2/A3")
    if src.data_type_str is not dst.data_type_str:
        raise ValueError("Sigmoid src/dst dtype must match")

    count = tile_op.attrs.get("cal_count")
    if count is None:
        count = math.prod(dst.shape) if dst.shape else 1
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("Sigmoid cal_count must be a positive int")
    workspace, tmp_bytes = _workspace(tile_op, dtype, count)
    split_size = min(count, tmp_bytes // dtype.size)
    if split_size <= 0:
        raise ValueError("Sigmoid workspace must hold at least one element")
    loop_count, tail = divmod(count, split_size)

    cce_list = []
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_MASK_COUNT,
                                    inputs=[src], outputs=[dst], attrs={}))
    cce_list.extend(_set_count_mask(tile_op, src, dst, split_size))
    for _ in range(loop_count):
        cce_list.extend(_sigmoid_chunk(tile_op, src, dst, workspace, split_size))
    if tail:
        cce_list.extend(_set_count_mask(tile_op, src, dst, tail))
        cce_list.extend(_sigmoid_chunk(tile_op, src, dst, workspace, tail))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_MASK_NORM,
                                    inputs=[src], outputs=[dst], attrs={}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.RESET_MASK,
                                    inputs=[src], outputs=[dst], attrs={}))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_sigmoid(
    tile_op: TileOpEntity, src: TileEntity, dst: TileEntity,
    *,
    builder=None,
) -> TileOpLatency:
    """Lower dav_c310 ``SigmoidImplVF`` in source order."""

    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or dst.data_type_str is not dtype:
        raise NotImplementedError("A5 Sigmoid supports matching FP16/FP32 src and dst")
    require_ub_operands([src, dst], "Sigmoid")
    count = tile_op.attrs.get("cal_count", tile_op.attrs.get("count"))
    if count is None:
        count = int(math.prod(dst.shape)) if dst.shape else 1
    if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
        raise ValueError("A5 Sigmoid cal_count must be a positive int")
    if count > math.prod(dst.shape) or count > math.prod(src.shape):
        raise ValueError("A5 Sigmoid cal_count exceeds src or dst size")
    repeat_stride, repeat_times = repeat_geometry(tile_op, count, DType.FP32)

    src_mem = indexed_tensor_value(src, f"SigmoidImplVF_repeat * {repeat_stride}", builder=builder)
    dst_mem = indexed_tensor_value(dst, f"SigmoidImplVF_repeat * {repeat_stride}", builder=builder)
    preg = mask_value(DType.FP32, "preg", builder=builder)
    sreg = scalar_value("count", value=count, builder=builder)
    minus_one = scalar_value("minus_one", dtype=DType.FP32, value=-1.0, builder=builder)
    one = scalar_value("one", dtype=DType.FP32, value=1.0, builder=builder)
    src_t = reg_value(dtype, "src_reg", builder=builder)
    cast_reg = reg_value(DType.FP32, "cast_reg", builder=builder)
    tmp_reg = reg_value(DType.FP32, "tmp_reg", builder=builder)
    dst_reg = reg_value(DType.FP32, "dst_reg", builder=builder)

    body = [lower_reg_update_mask(preg, sreg, DType.FP32)]
    if dtype is DType.FP16:
        body.extend([
            lower_reg_load_align(src_t, src_mem, load_dist="DIST_UNPACK_B16"),
            lower_reg_cast(cast_reg, src_t, preg, DType.FP16, DType.FP32),
        ])
    else:
        body.append(lower_reg_load_align(cast_reg, src_mem))
    body.extend([
        lower_reg_muls(tmp_reg, cast_reg, minus_one, preg, DType.FP32),
        lower_reg_exp(tmp_reg, tmp_reg, preg, DType.FP32),
        lower_reg_adds(tmp_reg, tmp_reg, one, preg, DType.FP32),
        lower_reg_duplicate(dst_reg, one, preg, DType.FP32, source_kind="scalar"),
        lower_reg_div(dst_reg, dst_reg, tmp_reg, preg, DType.FP32),
    ])
    if dtype is DType.FP16:
        body.extend([
            lower_reg_cast(src_t, dst_reg, preg, DType.FP32, DType.FP16),
            lower_reg_store_align(dst_mem, src_t, preg, store_dist="DIST_PACK_B32"),
        ])
    else:
        body.append(lower_reg_store_align(dst_mem, dst_reg, preg))
    return evaluate_structured_segment(
        tile_op,
        api_name="Sigmoid",
        source_impl="SigmoidImplVF",
        terminal=VInst.VEXP,
        dtype=dtype,
        count=count,
        repeat=repeat_times,
        repeat_stride=repeat_stride,
        body=[VfLoopEntity(count=repeat_times, unroll=1, body=body, name="SigmoidImplVF_repeat")],
        builder=builder,
    )


def _workspace(tile_op: TileOpEntity, dtype: DType, count: int) -> tuple[TileEntity, int]:
    """处理 `_workspace` 的职责。"""
    mode = tile_op.attrs.get("tmp_buffer_mode", "framework")
    if mode not in {"framework", "explicit"}:
        raise ValueError("Sigmoid tmp_buffer_mode must be framework or explicit")
    if mode == "explicit":
        if len(tile_op.i_operand) != 2:
            raise ValueError("Sigmoid explicit mode requires a workspace operand")
        workspace = tile_op.i_operand[1]
        if workspace.buffer_type is not MemLoc.UB or workspace.data_type_str is not dtype:
            raise ValueError("Sigmoid workspace must be a same-dtype UB tensor")
        actual_bytes = math.prod(workspace.shape) * dtype.size if workspace.shape else dtype.size
    else:
        if len(tile_op.i_operand) != 1:
            raise ValueError("Sigmoid framework mode must not receive an explicit workspace")
        requested = tile_op.attrs.get("tmp_buffer_bytes")
        if not isinstance(requested, int) or isinstance(requested, bool) or requested <= 0:
            raise ValueError(
                "Sigmoid framework mode requires positive tmp_buffer_bytes from PopStackBuffer"
            )
        actual_bytes = requested
        workspace = TileEntity(
            magic=f"{tile_op.magic}:stackBuffer",
            data_type_str=dtype,
            buffer_type=MemLoc.UB,
            shape=[max(1, actual_bytes // dtype.size)],
        )
    requested = tile_op.attrs.get("tmp_buffer_bytes")
    if requested is not None:
        if not isinstance(requested, int) or requested <= 0:
            raise ValueError("Sigmoid tmp_buffer_bytes must be a positive int")
        actual_bytes = min(actual_bytes, requested) if mode == "explicit" else requested
        workspace.shape = [max(1, actual_bytes // dtype.size)]
    return workspace, actual_bytes


def _set_count_mask(tile_op, src, dst, count):
    """设置count mask相关内容。"""
    return lower_api_child(tile_op, TileOpCode.SET_VECTOR_MASK, inputs=[src], outputs=[dst],
                           attrs={"cce_args": [0, count]})


def _pipe_v(tile_op, src, dst):
    """处理 `_pipe_v` 的职责。"""
    return lower_api_child(tile_op, TileOpCode.PIPE_BARRIER, inputs=[src], outputs=[dst],
                           attrs={"pipe": CcePipe.PIPE_V})


def _sigmoid_chunk(tile_op, src, dst, workspace, count):
    """处理 `_sigmoid_chunk` 的职责。"""
    cce_list = list(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.MULS, inputs=[src], outputs=[dst],
                                    attrs={"count": count, "scalar": -1.0, "is_set_mask": False}))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.EXP, inputs=[dst], outputs=[dst],
                                    attrs={"overload": "mask", "repeat_time": 1,
                                           "is_set_mask": False}, version=1))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.ADDS, inputs=[dst], outputs=[dst],
                                    attrs={"count": count, "scalar": 1.0, "is_set_mask": False}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.DUPLICATE, inputs=[], outputs=[workspace],
                                    attrs={"count": count, "scalar": 1.0, "is_set_mask": False}))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.DIV, inputs=[workspace, dst], outputs=[dst],
                                    attrs={"overload": "mask", "repeat_time": 1,
                                           "is_set_mask": False}))
    cce_list.extend(_pipe_v(tile_op, src, dst))
    return cce_list


__all__ = ["ascend_c_api_sigmoid"]
