# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

import math

from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch, tile_op_dispatch_cce
from core.common.cce_vinst import CceHardEvent, CcePipe
from core.common.entity import DType, MemLoc
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import VInst


def lower_reduce(tile_op: TileOpEntity, inst: VInst) -> TileOpLatency:
    # The opcode is shared with the older logical reduction DSL. Ascend C MIR
    # always carries an explicit overload, while logical reductions may carry
    # axis/keepdim and scheduling attrs. Do not use attrs emptiness as the
    # discriminator.
    """下沉reduce相关内容。"""
    if "overload" not in tile_op.attrs:
        dispatch = tile_op_dispatch if tile_op.context.evaluate_cce else tile_op_dispatch_cce
        return dispatch(tile_op, TileOpType.ASCEND_C_API, version=0)
    dtype = require_dtype(tile_op, {DType.FP16, DType.FP32})
    if any(op.buffer_type is not MemLoc.UB for op in tile_op.i_operand + tile_op.o_operand):
        raise ValueError(f"{tile_op.opcode.value} only supports UB tensors on A2/A3")
    overload = tile_op.attrs.get("overload", "high_level")
    if overload == "high_level":
        return _lower_high_level(tile_op, inst, dtype)
    if overload not in {"mask", "count", "basic"}:
        raise NotImplementedError(f"{tile_op.opcode.value} overload {overload!r} is not modeled")

    repeat = tile_op.attrs.get("repeat_time")
    stride = tile_op.attrs.get("src_repeat_stride")
    repeat = 1 if repeat is None else repeat
    stride = 8 if stride is None else stride
    if not isinstance(repeat, int) or not 0 <= repeat <= 255:
        raise ValueError(f"{tile_op.opcode.value} repeat_time must be in [0, 255]")
    if not isinstance(stride, int) or stride < 0:
        raise ValueError(f"{tile_op.opcode.value} src_repeat_stride must be non-negative")
    count = tile_op.attrs.get("count")
    mask = tile_op.attrs.get("mask")
    if overload == "count":
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"{tile_op.opcode.value} count must be a non-negative int")
        if count == 0:
            return evaluate_cce_latency(tile_op, [])
        if inst is VInst.VCADD:
            return evaluate_cce_latency(tile_op, _reduce_sum_count(tile_op, dtype, count))
        return evaluate_cce_latency(tile_op, _reduce_maxmin_count(tile_op, inst, dtype, count))
    if mask is None:
        mask = 256 // dtype.size

    cce_list = _mask_prefix(tile_op, mask)
    cce_list.append(CceInst(inst, dtype=dtype, repeat=repeat, args={
        "dstRepeatStride": 1,
        "srcBlockStride": 1,
        "srcRepeatStride": stride,
        "order": "ORDER_VALUE_INDEX" if inst in {VInst.VCMAX, VInst.VCMIN} else "ORDER_ONLY_VALUE",
    }))
    return evaluate_cce_latency(tile_op, cce_list)


def _event_pair(tile_op: TileOpEntity, event: CceHardEvent) -> list[CceInst]:
    cce_list = list(lower_child(
        tile_op, TileOpCode.SET_FLAG, attrs={"event": event, "event_id": 0}
    ).cce_list)
    cce_list.extend(lower_child(
        tile_op, TileOpCode.WAIT_FLAG, attrs={"event": event, "event_id": 0}
    ).cce_list)
    return cce_list


def _reduce_sum_count(tile_op: TileOpEntity, dtype: DType, count: int) -> list[CceInst]:
    """Lower dav-c220's accumulator-register ReduceSum count overload."""

    cce_list = list(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    cce_list.extend(_count_mask(tile_op, count))
    cce_list.append(CceInst(VInst.VCADD, dtype=dtype, repeat=1, args={
        "dstRepeatStride": 1,
        "srcBlockStride": 1,
        "srcRepeatStride": 8,
        "order": "ORDER_ONLY_VALUE",
    }))
    cce_list.extend(_event_pair(tile_op, CceHardEvent.V_S))
    cce_list.append(CceInst(VInst.GET_ACC_VAL, dtype=dtype, repeat=1))
    cce_list.append(CceInst(
        VInst.SCALAR_UB_STORE,
        dtype=dtype,
        repeat=1,
        args={"dependency_source": "accumulator"},
    ))
    cce_list.extend(_event_pair(tile_op, CceHardEvent.S_V))
    cce_list.extend(_event_pair(tile_op, CceHardEvent.S_MTE3))
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(
        tile_op, TileOpCode.SET_VECTOR_MASK, attrs={"cce_args": [-1, -1]}
    ).cce_list)
    return cce_list


def _reduce_maxmin_count(
    tile_op: TileOpEntity,
    inst: VInst,
    dtype: DType,
    count: int,
) -> list[CceInst]:
    """Lower the CANN 9.0 dav-c220 Level-2 count algorithm.

    Unlike ReduceSum, max/min use normal bit masks and materialize each stage
    in UB.  A tail therefore executes body, tail and final two-value reductions
    with scalar hand-offs between them.
    """

    per_repeat = 256 // dtype.size
    repeat, tail = divmod(count, per_repeat)
    body_count = per_repeat
    if repeat == 0:
        repeat = 1
        body_count = count
        tail = 0

    # Preserve the scalar control path selected by the public count overload:
    # the short branch has six scalar instructions; the body/tail branch has
    # ten. SCALAR_OP uses the configured dependent scalar-ALU issue rate,
    # rather than a Reduce API-specific term.
    cce_list = [CceInst(VInst.SCALAR_OP, repeat=6 if count < per_repeat else 10)]
    cce_list.extend(_maxmin_no_index(tile_op, inst, dtype, body_count, repeat))
    if tail == 0:
        return cce_list

    # ReduceTailCompute first reads the body value and index from dst.
    cce_list.extend(_event_pair(tile_op, CceHardEvent.V_S))
    cce_list.extend(CceInst(VInst.SCALAR_UB_LOAD, dtype=dtype) for _ in range(2))

    cce_list.extend(_maxmin_no_index(tile_op, inst, dtype, tail, 1))

    # Then read the tail value/index, publish the two candidate values to UB,
    # and run a final two-element max/min reduction.
    cce_list.extend(_event_pair(tile_op, CceHardEvent.V_S))
    cce_list.extend(CceInst(VInst.SCALAR_UB_LOAD, dtype=dtype) for _ in range(2))
    cce_list.extend(
        CceInst(VInst.SCALAR_UB_STORE, dtype=dtype, args={"dependency_source": "scalar_ub"})
        for _ in range(2)
    )
    cce_list.extend(_event_pair(tile_op, CceHardEvent.S_V))
    cce_list.extend(_maxmin_no_index(tile_op, inst, dtype, 2, 1))
    return cce_list


def _maxmin_no_index(
    tile_op: TileOpEntity,
    inst: VInst,
    dtype: DType,
    mask: int,
    repeat: int,
) -> list[CceInst]:
    """Lower ReduceImplNoIndex, including its final UB-to-scalar hand-off."""

    cce_list: list[CceInst] = []
    if repeat == 1:
        cce_list.extend(_maxmin_primitive(tile_op, inst, dtype, mask, 1))
    else:
        cce_list.extend(_maxmin_primitive(tile_op, inst, dtype, mask, repeat))
        result_count = 2 * repeat
        cce_list.extend(_vector_barrier(tile_op))
        while result_count > 256 // dtype.size:
            result_count = _append_maxmin_compaction(
                cce_list, tile_op, inst, dtype, result_count
            )
            cce_list.extend(_vector_barrier(tile_op))
        cce_list.extend(_maxmin_primitive(tile_op, inst, dtype, result_count, 1))

    cce_list.extend(_event_pair(tile_op, CceHardEvent.V_S))
    cce_list.append(CceInst(VInst.SCALAR_UB_LOAD, dtype=dtype, repeat=1))
    cce_list.append(CceInst(
        VInst.SCALAR_UB_STORE,
        dtype=dtype,
        repeat=1,
        args={"dependency_source": "scalar_ub"},
    ))
    cce_list.extend(_event_pair(tile_op, CceHardEvent.S_V))
    cce_list.extend(_event_pair(tile_op, CceHardEvent.S_MTE3))
    return cce_list


def _maxmin_primitive(
    tile_op: TileOpEntity,
    inst: VInst,
    dtype: DType,
    mask: int,
    repeat: int,
) -> list[CceInst]:
    cce_list = _mask_prefix(tile_op, mask)
    cce_list.append(CceInst(inst, dtype=dtype, repeat=repeat, args={
        "dstRepeatStride": 1,
        "srcBlockStride": 1,
        "srcRepeatStride": 8,
        "order": "ORDER_VALUE_INDEX",
    }))
    return cce_list


def _append_maxmin_compaction(
    cce_list: list[CceInst],
    tile_op: TileOpEntity,
    inst: VInst,
    dtype: DType,
    result_count: int,
) -> int:
    per_repeat = 256 // dtype.size
    full, tail = divmod(result_count, per_repeat)
    if full:
        cce_list.extend(_maxmin_primitive(tile_op, inst, dtype, per_repeat, full))
    if tail:
        cce_list.extend(_maxmin_primitive(tile_op, inst, dtype, tail, 1))
    return 2 * (full + int(tail != 0))


def _lower_high_level(tile_op: TileOpEntity, inst: VInst, dtype: DType) -> TileOpLatency:
    """下沉high level相关内容。"""
    pattern = tile_op.attrs.get("pattern", "DEFAULT")
    if pattern == "DEFAULT":
        pattern = "AR"
    if pattern not in {"AR", "RA"}:
        raise ValueError(f"{tile_op.opcode.value} pattern must be AR or RA")
    src_shape = tile_op.attrs.get("src_shape") or tile_op.i_operand[0].shape
    if not isinstance(src_shape, (list, tuple)) or len(src_shape) != 2:
        raise ValueError(f"{tile_op.opcode.value} src_shape must contain [first, last]")
    first, last = (int(src_shape[0]), int(src_shape[1]))
    if first < 0 or last < 0:
        raise ValueError(f"{tile_op.opcode.value} src_shape values must be non-negative")
    if pattern == "RA":
        return _lower_high_level_ra(tile_op, inst, dtype, first, last)
    return _lower_high_level_ar(tile_op, inst, dtype, first, last)


def _lower_high_level_ar(
    tile_op: TileOpEntity, inst: VInst, dtype: DType, first: int, last: int,
) -> TileOpLatency:
    """下沉high level ar相关内容。"""
    if inst is VInst.VCADD:
        return _lower_sum_ar(tile_op, dtype, first, last)
    return _lower_maxmin_ar(tile_op, inst, dtype, first, last)


def _lower_sum_ar(tile_op: TileOpEntity, dtype: DType, first: int, last: int) -> TileOpLatency:
    """下沉sum ar相关内容。"""
    if dtype is not DType.FP32:
        raise NotImplementedError("dav_c220 high-level ReduceSum supports only FP32")
    if first == 0 or last == 0:
        return evaluate_cce_latency(tile_op, [])
    ele_per_block = 32 // dtype.size
    ele_per_repeat = 256 // dtype.size
    is_reuse = bool(tile_op.attrs.get("is_reuse_source", False))
    cce_list = []
    if last <= ele_per_block:
        # ReduceSumAr* routes directly to BlkReduceForLoop.
        repeat = math.ceil(first / 8)
        _append_repeat_chunks(cce_list, VInst.VCADD, dtype, repeat)
    elif last <= ele_per_repeat:
        # ReduceSumArCompute uses WholeReduceSum in groups of at most 248 rows.
        remaining = first
        while remaining:
            current = min(remaining, 248)
            cce_list.extend(_normal_mask(tile_op, last, dtype))
            cce_list.extend(_fixed_reduce_api(tile_op, VInst.VCADD, dtype, current, whole=True))
            remaining -= current
    else:
        split_k = 1 << (last.bit_length() - 1)
        per_row = max(ele_per_block, split_k)
        if last == split_k:
            per_row //= 2
        remaining_rows = first
        while remaining_rows:
            rows = min(remaining_rows, 248)
            if not is_reuse:
                cce_list.extend(_ub_copy_api(tile_op, rows, per_row, dtype))
            tail = last - per_row
            full_tail, tail_remain = divmod(tail, ele_per_repeat)
            if full_tail and full_tail < rows and per_row // ele_per_block <= 255:
                for _ in range(full_tail):
                    cce_list.extend(_normal_mask(tile_op, ele_per_repeat, dtype))
                    cce_list.extend(_binary_api(tile_op, TileOpCode.ADD, repeat=rows))
                if tail_remain:
                    cce_list.extend(_normal_mask(tile_op, tail_remain, dtype))
                    cce_list.extend(_binary_api(tile_op, TileOpCode.ADD, repeat=rows))
            else:
                cce_list.extend(_count_mask(tile_op, tail))
                for _ in range(rows):
                    cce_list.extend(_binary_api(tile_op, TileOpCode.ADD, repeat=1))
            tmp_k = per_row
            cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
            while tmp_k > ele_per_repeat:
                cce_list.extend(_count_mask(tile_op, rows * tmp_k))
                cce_list.append(CceInst(VInst.VCGADD, dtype=dtype, repeat=1))
                tmp_k //= 2
            cce_list.extend(_count_mask(tile_op, rows * ele_per_repeat))
            cce_list.extend(_fixed_reduce_api(tile_op, VInst.VCADD, dtype, 1, whole=False))
            cce_list.extend(_count_mask(tile_op, rows * ele_per_block))
            cce_list.extend(_fixed_reduce_api(tile_op, VInst.VCADD, dtype, 1, whole=False))
            remaining_rows -= rows
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_maxmin_ar(
    tile_op: TileOpEntity, inst: VInst, dtype: DType, first: int, last: int,
) -> TileOpLatency:
    """下沉maxmin ar相关内容。"""
    per_repeat = 256 // dtype.size
    per_block = 32 // dtype.size
    if first == 0 or last == 0:
        return evaluate_cce_latency(tile_op, [])
    is_reuse = bool(tile_op.attrs.get("is_reuse_source", False))
    binary_opcode = TileOpCode.MAX if inst is VInst.VCMAX else TileOpCode.MIN
    cce_list = []
    if last < per_block:
        _append_repeat_chunks(cce_list, inst, dtype, math.ceil(first / 8))
    elif last == per_block:
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
        cce_list.extend(_count_mask(tile_op, first * last))
        cce_list.extend(_fixed_reduce_api(tile_op, inst, dtype, 1, whole=False))
    else:
        cce_list = list(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
        unit = per_block if last < per_repeat else per_repeat
        if not is_reuse:
            cce_list.extend(_count_mask(tile_op, first * unit))
            cce_list.extend(_adds_api(tile_op))
        part_count, tail = divmod(last, unit)
        for _ in range(1, part_count):
            cce_list.extend(_count_mask(tile_op, first * unit))
            cce_list.extend(_binary_api(tile_op, binary_opcode, repeat=1))
        if tail:
            cce_list.extend(_normal_mask(tile_op, tail, dtype))
            remaining = first
            while remaining:
                current = min(remaining, 255)
                cce_list.extend(_binary_api(tile_op, binary_opcode, repeat=current))
                remaining -= current
            cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
        if dtype is DType.FP16 and unit == per_repeat:
            cce_list.extend(_fixed_reduce_api(tile_op, inst, dtype, first, whole=True))
        elif unit == per_repeat:
            cce_list.extend(_count_mask(tile_op, first * per_repeat))
            cce_list.extend(_fixed_reduce_api(tile_op, inst, dtype, 1, whole=False))
            cce_list.extend(_count_mask(tile_op, first * 8))
            cce_list.extend(_fixed_reduce_api(tile_op, inst, dtype, 1, whole=False))
        else:
            cce_list.extend(_count_mask(tile_op, first * per_block))
            cce_list.extend(_fixed_reduce_api(tile_op, inst, dtype, 1, whole=False))
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_high_level_ra(
    tile_op: TileOpEntity, inst: VInst, dtype: DType, first: int, last: int,
) -> TileOpLatency:
    """下沉high level ra相关内容。"""
    if first == 0 or last == 0:
        return evaluate_cce_latency(tile_op, [])
    is_reuse = tile_op.attrs.get("is_reuse_source", False)
    if not isinstance(is_reuse, bool):
        raise TypeError(f"{tile_op.opcode.value} is_reuse_source must be bool")
    ele_per_block = 32 // dtype.size
    padded_last = math.ceil(last / ele_per_block) * ele_per_block
    split_k = 1 << (first.bit_length() - 1)
    remain = first - split_k
    binary_opcode = TileOpCode.ADD if inst is VInst.VCADD else (
        TileOpCode.MAX if inst is VInst.VCMAX else TileOpCode.MIN
    )
    cce_list = list(lower_child(tile_op, TileOpCode.SET_MASK_COUNT).cce_list)
    if not is_reuse and split_k == 1 and remain == 0:
        cce_list.extend(_count_mask(tile_op, last))
        cce_list.extend(_adds_api(tile_op))
    else:
        if remain:
            if not is_reuse:
                cce_list.extend(_count_mask(tile_op, split_k * padded_last))
                cce_list.extend(_adds_api(tile_op))
                cce_list.extend(_vector_barrier(tile_op))
            cce_list.extend(_count_mask(tile_op, remain * padded_last))
            cce_list.extend(_binary_api(tile_op, binary_opcode, repeat=1))
            cce_list.extend(_vector_barrier(tile_op))
        elif not is_reuse and split_k > 1:
            split_k //= 2
            cce_list.extend(_count_mask(tile_op, split_k * padded_last))
            cce_list.extend(_binary_api(tile_op, binary_opcode, repeat=1))
            cce_list.extend(_vector_barrier(tile_op))
        while split_k > 1:
            split_k //= 2
            cce_list.extend(_count_mask(tile_op, split_k * padded_last))
            cce_list.extend(_binary_api(tile_op, binary_opcode, repeat=1))
            cce_list.extend(_vector_barrier(tile_op))
        cce_list.extend(_count_mask(tile_op, last))
        cce_list.extend(_adds_api(tile_op))
    cce_list.extend(_vector_barrier(tile_op))
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.RESET_MASK).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _vector_barrier(tile_op: TileOpEntity) -> list[CceInst]:
    """处理 `_vector_barrier` 的职责。"""
    return list(lower_child(tile_op, TileOpCode.PIPE_BARRIER,
                            attrs={"pipe": CcePipe.PIPE_V}).cce_list)


def _count_mask(tile_op: TileOpEntity, count: int) -> list[CceInst]:
    """处理 `_count_mask` 的职责。"""
    return list(lower_child(tile_op, TileOpCode.SET_VECTOR_MASK,
                            attrs={"cce_args": [0, count]}).cce_list)


def _normal_mask(tile_op: TileOpEntity, count: int, dtype: DType) -> list[CceInst]:
    """处理 `_normal_mask` 的职责。"""
    cce_list = list(lower_child(tile_op, TileOpCode.SET_MASK_NORM).cce_list)
    cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK,
                                attrs={"len": count, "dtype": dtype}).cce_list)
    return cce_list


def _binary_api(tile_op: TileOpEntity, opcode: TileOpCode, *, repeat: int) -> list[CceInst]:
    """处理 `_binary_api` 的职责。"""
    inputs = [tile_op.i_operand[0], tile_op.i_operand[0]]
    outputs = [tile_op.o_operand[0]]
    return list(lower_api_child(
        tile_op, opcode, inputs=inputs, outputs=outputs,
        attrs={"overload": "mask", "repeat_time": repeat, "is_set_mask": False},
        version=1,
    ))


def _adds_api(tile_op: TileOpEntity) -> list[CceInst]:
    """处理 `_adds_api` 的职责。"""
    return list(lower_api_child(
        tile_op, TileOpCode.ADDS, inputs=[tile_op.i_operand[0]], outputs=[tile_op.o_operand[0]],
        attrs={"count": 1, "scalar": 0, "is_set_mask": False}, version=1,
    ))


def _ub_copy_api(tile_op: TileOpEntity, rows: int, row_size: int, dtype: DType) -> list[CceInst]:
    """处理 `_ub_copy_api` 的职责。"""
    if len(tile_op.i_operand) < 2:
        raise ValueError(f"{tile_op.opcode.value} high-level overload requires workspace input")
    return list(lower_api_child(
        tile_op, TileOpCode.DATA_COPY,
        inputs=[tile_op.i_operand[0]], outputs=[tile_op.o_operand[0]],
        attrs={
            "overload": "params", "block_count": rows,
            "block_len": row_size * dtype.size // 32,
            "src_stride": max(0, (math.ceil(tile_op.i_operand[0].shape[-1] / (32 // dtype.size))
                                  * (32 // dtype.size) - row_size) * dtype.size // 32),
            "dst_stride": 0,
        },
        version=1,
    ))


def _fixed_reduce_api(
    tile_op: TileOpEntity, inst: VInst, dtype: DType, repeat: int, *, whole: bool,
) -> list[CceInst]:
    """处理 `_fixed_reduce_api` 的职责。"""
    opcode = None
    if inst is VInst.VCADD:
        opcode = TileOpCode.WHOLE_REDUCE_SUM if whole else TileOpCode.BLOCK_REDUCE_SUM
    elif inst is VInst.VCMAX:
        opcode = TileOpCode.WHOLE_REDUCE_MAX if whole else TileOpCode.BLOCK_REDUCE_MAX
    if opcode is None:
        cce_list = []
        _append_repeat_chunks(cce_list, inst, dtype, repeat)
        return cce_list
    cce_list = []
    remaining = repeat
    while remaining:
        current = min(remaining, 255)
        cce_list.extend(lower_api_child(
            tile_op, opcode, inputs=tile_op.i_operand,
            outputs=tile_op.o_operand, attrs={"repeat_time": current, "is_set_mask": False},
            version=1,
        ))
        remaining -= current
    return cce_list


def _append_repeat_chunks(
    cce_list: list[CceInst],
    inst: VInst,
    dtype: DType,
    repeat: int,
) -> None:
    """处理 `_append_repeat_chunks` 的职责。"""
    remaining = repeat
    while remaining:
        current = min(remaining, 255)
        cce_list.append(CceInst(inst, dtype=dtype, repeat=current))
        remaining -= current


def _mask_prefix(tile_op: TileOpEntity, mask) -> list[CceInst]:
    """处理 `_mask_prefix` 的职责。"""
    if isinstance(mask, int):
        attrs = {"len": mask, "dtype": tile_op.i_operand[0].data_type_str}
    elif isinstance(mask, (list, tuple)) and len(mask) == 2:
        attrs = {"cce_args": [mask[1], mask[0]]}
    else:
        raise TypeError(f"{tile_op.opcode.value} mask must be int or a two-item sequence")
    return list(lower_child(tile_op, TileOpCode.SET_MASK, attrs=attrs).cce_list)


__all__ = ["lower_reduce"]
