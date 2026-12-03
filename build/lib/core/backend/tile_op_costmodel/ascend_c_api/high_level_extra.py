# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api._common import resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_handler
from core.common.cce_vinst import CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType


def _count(tile_op: TileOpEntity) -> int:
    """处理 `_count` 的职责。"""
    value = tile_op.attrs.get("cal_count") or tile_op.attrs.get("count")
    if value is not None:
        if not isinstance(value, int):
            raise TypeError(f"{tile_op.opcode.value} count must be int")
        return value
    tensor = tile_op.o_operand[0] if tile_op.o_operand else tile_op.i_operand[0]
    return int(math.prod(int(dim) for dim in tensor.shape)) if tensor.shape else 1


def _tmp(parent: TileOpEntity, name: str, like: TileEntity, *, dtype: DType | None = None,
         shape: list[int] | None = None) -> TileEntity:
    """处理 `_tmp` 的职责。"""
    return TileEntity(
        f"{parent.magic}:{name}",
        dtype or like.data_type_str,
        MemLoc.UB,
        list(shape or like.shape),
    )


def _pipe(tile_op: TileOpEntity) -> list:
    """处理 `_pipe` 的职责。"""
    return lower_api_child(
        tile_op,
        TileOpCode.PIPE_BARRIER,
        inputs=[],
        outputs=[],
        attrs={"pipe": CcePipe.PIPE_V},
    )


def _unary(tile_op: TileOpEntity, opcode: TileOpCode, src: TileEntity, dst: TileEntity,
           count: int, attrs: dict | None = None) -> list:
    """处理 `_unary` 的职责。"""
    return lower_api_child(
        tile_op,
        opcode,
        inputs=[src],
        outputs=[dst],
        attrs={"count": count, **(attrs or {})},
    )


def _binary(tile_op: TileOpEntity, opcode: TileOpCode, lhs: TileEntity, rhs: TileEntity,
            dst: TileEntity, count: int, attrs: dict | None = None) -> list:
    """处理 `_binary` 的职责。"""
    return lower_api_child(
        tile_op,
        opcode,
        inputs=[lhs, rhs],
        outputs=[dst],
        attrs={"count": count, **(attrs or {})},
    )


def _scalar(tile_op: TileOpEntity, opcode: TileOpCode, src: TileEntity, dst: TileEntity,
            scalar: float, count: int) -> list:
    """处理 `_scalar` 的职责。"""
    return _unary(tile_op, opcode, src, dst, count, {"scalar": scalar})


def _reduce(tile_op: TileOpEntity, opcode: TileOpCode, src: TileEntity, dst: TileEntity,
            first: int, last: int) -> list:
    """处理 `_reduce` 的职责。"""
    return lower_api_child(
        tile_op,
        opcode,
        inputs=[src],
        outputs=[dst],
        attrs={
            "overload": "high_level",
            "pattern": "AR",
            "src_shape": [first, last],
            "is_reuse_source": False,
        },
    )


@tile_op_handler(TileOpCode.TANH, TileOpType.ASCEND_C_API, version=1,
                 arch=ArchFamily.A2_A3)
def ascend_c_api_tanh(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_tanh` 的职责。"""
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError("Tanh requires one input and one output")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    if src.data_type_str not in {DType.FP16, DType.FP32} or dst.data_type_str is not src.data_type_str:
        raise NotImplementedError("Tanh dav_c220 path requires matching FP16/FP32 src and dst")
    count = _count(tile_op)
    tmp_bytes = tile_op.attrs.get("tmp_buffer_bytes")
    if not isinstance(tmp_bytes, int) or isinstance(tmp_bytes, bool) or tmp_bytes <= 0:
        raise ValueError("Tanh requires positive attrs['tmp_buffer_bytes'] from the shared workspace")
    fp32_elements = tmp_bytes // DType.FP32.size
    stack_size = fp32_elements // (2 if src.data_type_str is DType.FP16 else 1)
    stack_size = stack_size // 32 * 32
    if stack_size <= 0:
        raise ValueError("Tanh workspace is too small for one aligned stack chunk")

    temp_conv = _tmp(tile_op, "tempTensorConv", dst, dtype=DType.FP32, shape=[stack_size])
    tmp_clip = _tmp(tile_op, "tmpClip", dst, dtype=DType.FP32, shape=[stack_size])
    cce_list = []
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_MASK_COUNT,
                                    inputs=[src], outputs=[dst], attrs={}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_VECTOR_MASK,
                                    inputs=[src], outputs=[dst], attrs={"cce_args": [0, stack_size]}))

    rounds, tail = divmod(count, stack_size)
    for _ in range(rounds):
        cce_list.extend(_tanh_dav_c220_chunk(tile_op, src, dst, temp_conv, tmp_clip))
    if tail:
        cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_VECTOR_MASK,
                                        inputs=[src], outputs=[dst], attrs={"cce_args": [0, tail]}))
        cce_list.extend(_tanh_dav_c220_chunk(tile_op, src, dst, temp_conv, tmp_clip))

    cce_list.extend(lower_api_child(tile_op, TileOpCode.SET_MASK_NORM,
                                    inputs=[src], outputs=[dst], attrs={}))
    cce_list.extend(lower_api_child(tile_op, TileOpCode.RESET_MASK,
                                    inputs=[src], outputs=[dst], attrs={}))
    return evaluate_cce_latency(tile_op, cce_list)


def _masked_unary(tile_op, opcode, src, dst, *, scalar=None):
    attrs = {"overload": "mask", "repeat_time": 1, "is_set_mask": False}
    if scalar is not None:
        attrs["scalar"] = scalar
    return lower_api_child(tile_op, opcode, inputs=[src], outputs=[dst], attrs=attrs, version=1)


def _tanh_dav_c220_chunk(tile_op, src, dst, temp_conv, tmp_clip):
    """TanhCompute/TanhFormulaImpl from CANN 9.0 tanh_common_impl.h."""

    cce_list = []
    formula_src = src
    formula_dst = dst
    if src.data_type_str is DType.FP16:
        cce_list.extend(lower_api_child(
            tile_op, TileOpCode.CAST, inputs=[src], outputs=[temp_conv], version=1,
            attrs={"overload": "mask", "repeat_time": 1, "is_set_mask": False,
                   "round_mode": "CAST_NONE", "dst_repeat_stride": 8, "src_repeat_stride": 4},
        ))
        cce_list.extend(_pipe(tile_op))
        formula_src = temp_conv
        formula_dst = temp_conv

    cce_list.extend(_masked_unary(tile_op, TileOpCode.MINS, formula_src, tmp_clip, scalar=8.8))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_masked_unary(tile_op, TileOpCode.MAXS, tmp_clip, tmp_clip, scalar=-8.8))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_masked_unary(tile_op, TileOpCode.MULS, tmp_clip, tmp_clip, scalar=2.0))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_masked_unary(tile_op, TileOpCode.EXP, tmp_clip, tmp_clip))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_masked_unary(tile_op, TileOpCode.ADDS, tmp_clip, formula_dst, scalar=-1.0))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_masked_unary(tile_op, TileOpCode.ADDS, tmp_clip, tmp_clip, scalar=1.0))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(lower_api_child(
        tile_op, TileOpCode.DIV, inputs=[formula_dst, tmp_clip], outputs=[formula_dst], version=1,
        attrs={"overload": "mask", "repeat_time": 1, "is_set_mask": False},
    ))
    cce_list.extend(_pipe(tile_op))

    if src.data_type_str is DType.FP16:
        cce_list.extend(lower_api_child(
            tile_op, TileOpCode.CAST, inputs=[temp_conv], outputs=[dst], version=1,
            attrs={"overload": "mask", "repeat_time": 1, "is_set_mask": False,
                   "round_mode": "CAST_NONE", "dst_repeat_stride": 4, "src_repeat_stride": 8},
        ))
        cce_list.extend(_pipe(tile_op))
    return cce_list


@tile_op_handler(TileOpCode.POWER, TileOpType.ASCEND_C_API, version=1,
                 arch=ArchFamily.A2_A3)
def ascend_c_api_power(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_power` 的职责。"""
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError("Power requires tensor operands and one output")
    dst = tile_op.o_operand[0]
    count = _count(tile_op)
    scalar_side = tile_op.attrs.get("scalar_side")
    scalar_value = tile_op.attrs.get("scalar")
    cce_list = []

    if scalar_side == "base":
        if scalar_value is None or float(scalar_value) <= 0:
            raise NotImplementedError("Power scalar-base path requires positive scalar base")
        exponent = tile_op.i_operand[0]
        log_base = _tmp(tile_op, "log_base", dst)
        cce_list.extend(_scalar(tile_op, TileOpCode.DUPLICATE, exponent, log_base,
                                math.log(float(scalar_value)), count))
        cce_list.extend(_binary(tile_op, TileOpCode.MUL, log_base, exponent, dst, count))
    else:
        base = tile_op.i_operand[0]
        log_base = _tmp(tile_op, "log_base", dst, dtype=DType.FP32 if base.data_type_str is DType.FP16 else None)
        cce_list.extend(_unary(tile_op, TileOpCode.LN, base, log_base, count))
        if scalar_side == "exponent":
            if scalar_value is None:
                raise ValueError("Power tensor-scalar path requires attrs['scalar']")
            cce_list.extend(_scalar(tile_op, TileOpCode.MULS, log_base, dst, float(scalar_value), count))
        else:
            if len(tile_op.i_operand) < 2:
                raise ValueError("Power tensor-tensor path requires base and exponent tensors")
            cce_list.extend(_binary(tile_op, TileOpCode.MUL, log_base, tile_op.i_operand[1], dst, count))

    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_unary(tile_op, TileOpCode.EXP, dst, dst, count))
    return evaluate_cce_latency(tile_op, cce_list)


@tile_op_handler(TileOpCode.SOFTMAX, TileOpType.ASCEND_C_API, version=1,
                 arch=ArchFamily.A2_A3)
def ascend_c_api_softmax(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_softmax` 的职责。"""
    return _softmax_like(tile_op, update=False)


@tile_op_handler(TileOpCode.SOFTMAX_FLASH_V2, TileOpType.ASCEND_C_API, version=1,
                 arch=ArchFamily.A2_A3)
def ascend_c_api_softmax_flash_v2(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_softmax_flash_v2` 的职责。"""
    return _softmax_like(tile_op, update=bool(tile_op.attrs.get("is_update", False)))


def _softmax_like(tile_op: TileOpEntity, *, update: bool) -> TileOpLatency:
    """处理 `_softmax_like` 的职责。"""
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError(f"{tile_op.opcode.value} requires input and output tensors")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    if len(src.shape) < 2:
        first, last = 1, int(src.shape[0])
    else:
        first = int(math.prod(int(dim) for dim in src.shape[:-1]))
        last = int(src.shape[-1])
    count = first * last
    row_shape = [first, 1]
    max_tensor = tile_op.o_operand[2] if len(tile_op.o_operand) > 2 else _tmp(tile_op, "max", dst, dtype=DType.FP32, shape=row_shape)
    sum_tensor = tile_op.o_operand[1] if len(tile_op.o_operand) > 1 else _tmp(tile_op, "sum", dst, dtype=DType.FP32, shape=row_shape)
    shifted = _tmp(tile_op, "shifted", dst)
    exp_tensor = _tmp(tile_op, "exp", dst)
    cce_list = []

    cce_list.extend(_reduce(tile_op, TileOpCode.REDUCE_MAX, src, max_tensor, first, last))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_binary(tile_op, TileOpCode.SUB, src, max_tensor, shifted, count))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_unary(tile_op, TileOpCode.EXP, shifted, exp_tensor, count))
    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_reduce(tile_op, TileOpCode.REDUCE_SUM, exp_tensor, sum_tensor, first, last))

    if update:
        if len(tile_op.i_operand) < 3:
            raise ValueError("SoftmaxFlashV2 update path requires in_exp_sum and in_max inputs")
        merged_max = _tmp(tile_op, "merged_max", max_tensor)
        exp_max = tile_op.o_operand[3] if len(tile_op.o_operand) > 3 else _tmp(tile_op, "exp_max", max_tensor)
        cce_list.extend(_binary(tile_op, TileOpCode.MAX, max_tensor, tile_op.i_operand[2], merged_max, first))
        cce_list.extend(_binary(tile_op, TileOpCode.SUB, tile_op.i_operand[2], merged_max, exp_max, first))
        cce_list.extend(_unary(tile_op, TileOpCode.EXP, exp_max, exp_max, first))
        cce_list.extend(_binary(tile_op, TileOpCode.MUL, exp_max, tile_op.i_operand[1], sum_tensor, first))
        cce_list.extend(_binary(tile_op, TileOpCode.ADD, sum_tensor, sum_tensor, sum_tensor, first))

    cce_list.extend(_pipe(tile_op))
    cce_list.extend(_binary(tile_op, TileOpCode.DIV, exp_tensor, sum_tensor, dst, count))
    return evaluate_cce_latency(tile_op, cce_list)


@tile_op_handler(TileOpCode.SORT, TileOpType.ASCEND_C_API, version=1,
                 arch=ArchFamily.A2_A3)
def ascend_c_api_sort(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_sort` 的职责。"""
    if len(tile_op.i_operand) < 2 or len(tile_op.o_operand) < 2:
        raise ValueError("Sort requires value/index inputs and value/index outputs")
    src, src_index = tile_op.i_operand[:2]
    dst, dst_index = tile_op.o_operand[:2]
    count = _count(tile_op)
    repeat = max(1, math.ceil(count / 32))
    is_full_sort = bool(tile_op.attrs.get("is_full_sort", False))
    cce_list = lower_api_child(
        tile_op,
        TileOpCode.SORT32,
        inputs=[src, src_index],
        outputs=[dst],
        attrs={"repeat_time": min(repeat, 255)},
    )
    if not is_full_sort:
        return evaluate_cce_latency(tile_op, cce_list)

    sorted_values = _tmp(tile_op, "sorted_values", dst)
    cce_list.extend(lower_api_child(
        tile_op,
        TileOpCode.MRGSORT,
        inputs=[dst, dst, dst, dst],
        outputs=[sorted_values],
        attrs={
            "element_lengths": [min(32, count)] * 4,
            "valid_bit": 0b1111,
            "repeat_time": min(repeat, 255),
            "if_exhausted_suspension": False,
        },
    ))
    cce_list.extend(lower_api_child(
        tile_op,
        TileOpCode.EXTRACT,
        inputs=[sorted_values],
        outputs=[dst, dst_index],
        attrs={"repeat_time": min(repeat, 255)},
    ))
    return evaluate_cce_latency(tile_op, cce_list)


@tile_op_handler(TileOpCode.TOPK, TileOpType.ASCEND_C_API, version=1,
                 arch=ArchFamily.A2_A3)
def ascend_c_api_topk(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `ascend_c_api_topk` 的职责。"""
    if len(tile_op.i_operand) < 2 or len(tile_op.o_operand) < 2:
        raise ValueError("TopK requires value/index inputs and value/index outputs")
    src, src_index = tile_op.i_operand[:2]
    dst, dst_index = tile_op.o_operand[:2]
    inner = tile_op.attrs.get("inner")
    k = tile_op.attrs.get("k", tile_op.attrs.get("n"))
    if isinstance(inner, str):
        inner = resolve_symbolic_int(inner, tile_op.attrs, "TopK inner", lo=1, hi=2**31 - 1)
    if isinstance(k, str):
        k = resolve_symbolic_int(k, tile_op.attrs, "TopK k", lo=1, hi=2**31 - 1)
    if inner is not None and k is not None and int(k) > int(inner):
        raise ValueError("TopK requires k <= inner")
    sort_dst = _tmp(tile_op, "sort_values", dst, shape=list(src.shape))
    sort_idx = _tmp(tile_op, "sort_index", dst_index, dtype=DType.INT32, shape=list(src_index.shape))
    cce_list = lower_api_child(
        tile_op,
        TileOpCode.SORT,
        inputs=[src, src_index],
        outputs=[sort_dst, sort_idx],
        attrs={"cal_count": int(inner) if isinstance(inner, int) else _count(tile_op)},
    )
    cce_list.extend(lower_api_child(
        tile_op,
        TileOpCode.DATA_COPY_UB2UB,
        inputs=[sort_dst],
        outputs=[dst],
        attrs={},
    ))
    cce_list.extend(lower_api_child(
        tile_op,
        TileOpCode.DATA_COPY_UB2UB,
        inputs=[sort_idx],
        outputs=[dst_index],
        attrs={},
    ))
    return evaluate_cce_latency(tile_op, cce_list)


__all__ = [
    "ascend_c_api_power",
    "ascend_c_api_softmax",
    "ascend_c_api_softmax_flash_v2",
    "ascend_c_api_sort",
    "ascend_c_api_tanh",
    "ascend_c_api_topk",
]
