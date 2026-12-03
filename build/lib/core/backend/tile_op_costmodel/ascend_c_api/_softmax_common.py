# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""Shared source lowerings for ``SoftMax`` and ``SoftmaxFlashV2``."""

import math
from .reg_api.continuous import indexed_tensor_value

from core.backend.tile_op_costmodel.ascend_c_api._child_api import lower_api_child
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_create_mask,
    lower_reg_div,
    lower_reg_duplicate,
    lower_reg_exp,
    lower_reg_fused_exp_sub,
    lower_reg_load_align,
    lower_reg_max,
    lower_reg_reduce_max,
    lower_reg_reduce_sum,
    lower_reg_store_align,
    lower_reg_sub,
    lower_reg_update_mask,
    lower_source_instruction,
    mask_value,
    reg_value,
    repeat_geometry,
    require_ub_operands,
    scalar_value,
    tensor_value,
)
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.common.entity import DType, MemLoc, VfMembarType
from core.common.cce_vinst import CcePipe
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity, VfMembarEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def _temp_tensor(
    tile_op: TileOpEntity,
    name: str,
    like: TileEntity,
    *,
    dtype: DType | None = None,
    shape: list[int] | None = None,
) -> TileEntity:
    return TileEntity(
        f"{tile_op.magic}:{name}",
        dtype or like.data_type_str,
        MemLoc.UB,
        list(shape or like.shape),
    )


def _lower_pipe(tile_op: TileOpEntity) -> list:
    return lower_api_child(
        tile_op, TileOpCode.PIPE_BARRIER, inputs=[], outputs=[], attrs={"pipe": CcePipe.PIPE_V}
    )


def _lower_unary(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    src: TileEntity,
    dst: TileEntity,
    count: int,
) -> list:
    return lower_api_child(
        tile_op, opcode, inputs=[src], outputs=[dst], attrs={"count": count}
    )


def _lower_binary(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    lhs: TileEntity,
    rhs: TileEntity,
    dst: TileEntity,
    count: int,
) -> list:
    return lower_api_child(
        tile_op, opcode, inputs=[lhs, rhs], outputs=[dst], attrs={"count": count}
    )


def _lower_reduce(
    tile_op: TileOpEntity,
    opcode: TileOpCode,
    src: TileEntity,
    dst: TileEntity,
    first: int,
    last: int,
) -> list:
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


def lower_a2_softmax_like(tile_op: TileOpEntity, *, update: bool) -> TileOpLatency:
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError(f"{tile_op.opcode.value} requires input and output tensors")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    first, last = _softmax_shape(src)
    count = first * last
    row_shape = [first, 1]
    max_tensor = tile_op.o_operand[2] if len(tile_op.o_operand) > 2 else _temp_tensor(
        tile_op, "max", dst, dtype=DType.FP32, shape=row_shape
    )
    sum_tensor = tile_op.o_operand[1] if len(tile_op.o_operand) > 1 else _temp_tensor(
        tile_op, "sum", dst, dtype=DType.FP32, shape=row_shape
    )
    shifted = _temp_tensor(tile_op, "shifted", dst)
    exp_tensor = _temp_tensor(tile_op, "exp", dst)
    cce_list = []
    cce_list.extend(_lower_reduce(tile_op, TileOpCode.REDUCE_MAX, src, max_tensor, first, last))
    cce_list.extend(_lower_pipe(tile_op))
    cce_list.extend(_lower_binary(tile_op, TileOpCode.SUB, src, max_tensor, shifted, count))
    cce_list.extend(_lower_pipe(tile_op))
    cce_list.extend(_lower_unary(tile_op, TileOpCode.EXP, shifted, exp_tensor, count))
    cce_list.extend(_lower_pipe(tile_op))
    cce_list.extend(_lower_reduce(tile_op, TileOpCode.REDUCE_SUM, exp_tensor, sum_tensor, first, last))
    if update:
        if len(tile_op.i_operand) < 3:
            raise ValueError("SoftmaxFlashV2 update path requires in_exp_sum and in_max inputs")
        merged_max = _temp_tensor(tile_op, "merged_max", max_tensor)
        exp_max = tile_op.o_operand[3] if len(tile_op.o_operand) > 3 else _temp_tensor(
            tile_op, "exp_max", max_tensor
        )
        cce_list.extend(_lower_binary(
            tile_op, TileOpCode.MAX, max_tensor, tile_op.i_operand[2], merged_max, first
        ))
        cce_list.extend(_lower_binary(
            tile_op, TileOpCode.SUB, tile_op.i_operand[2], merged_max, exp_max, first
        ))
        cce_list.extend(_lower_unary(tile_op, TileOpCode.EXP, exp_max, exp_max, first))
        cce_list.extend(_lower_binary(
            tile_op, TileOpCode.MUL, exp_max, tile_op.i_operand[1], sum_tensor, first
        ))
        cce_list.extend(_lower_binary(
            tile_op, TileOpCode.ADD, sum_tensor, sum_tensor, sum_tensor, first
        ))
    cce_list.extend(_lower_pipe(tile_op))
    cce_list.extend(_lower_binary(tile_op, TileOpCode.DIV, exp_tensor, sum_tensor, dst, count))
    return evaluate_cce_latency(tile_op, cce_list)


def _softmax_shape(src: TileEntity) -> tuple[int, int]:
    if not src.shape:
        return 1, 1
    if len(src.shape) == 1:
        return 1, int(src.shape[0])
    return int(math.prod(int(dim) for dim in src.shape[:-1])), int(src.shape[-1])


def lower_a5_softmax(tile_op: TileOpEntity, *, flash: bool, update: bool, builder=None) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if not tile_op.i_operand or not tile_op.o_operand:
        raise ValueError(f"A5 {tile_op.opcode.value} requires src and dst operands")
    src = tile_op.i_operand[0]
    dst = tile_op.o_operand[0]
    rows, last = _softmax_shape(src)
    # dav_3510 defaults to one 32-byte broadcast block per row. FlashV2
    # additionally exposes SOFTMAX_OUTPUT_WITHOUT_BRC; SoftMaxND uses broadcast.
    broadcast_stats = not flash or bool(tile_op.attrs.get("output_broadcast", True))
    stats_shape = [rows, 8] if broadcast_stats and not update else [rows]
    sum_tensor = tile_op.o_operand[1] if len(tile_op.o_operand) > 1 else _temp_tensor(
        tile_op, "sum", dst, dtype=DType.FP32, shape=stats_shape
    )
    max_tensor = tile_op.o_operand[2] if len(tile_op.o_operand) > 2 else _temp_tensor(
        tile_op, "max", dst, dtype=DType.FP32, shape=stats_shape
    )
    dtype = src.data_type_str
    sum_dtype = sum_tensor.data_type_str
    if dtype not in {DType.FP16, DType.FP32} or sum_dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("A5 SoftMax family supports FP16/FP32 data and reductions")
    if dst.data_type_str is not dtype or max_tensor.data_type_str is not sum_dtype:
        raise ValueError("A5 SoftMax family output dtypes do not match the source signatures")
    require_ub_operands([*tile_op.i_operand, *tile_op.o_operand], tile_op.opcode.value)
    repeat_stride, _ = repeat_geometry(tile_op, last, DType.FP32)
    src_k = tile_op.attrs.get("src_k", last)
    if not isinstance(src_k, int) or isinstance(src_k, bool) or src_k < last:
        raise ValueError("A5 SoftMax src_k must be an int no smaller than origin_k")
    is_nz = bool(tile_op.attrs.get("is_data_format_nz", False))
    is_basic_block = bool(tile_op.attrs.get("is_basic_block", False))
    if update:
        if not is_nz and rows == 1 and last <= repeat_stride:
            return _lower_a5_flash_update(
                tile_op, src, dst, sum_tensor, max_tensor, rows, last, src_k, repeat_stride
            ,    builder=builder,
            )
        source_impl = _select_a5_update_impl(
            is_nz=is_nz, is_basic_block=is_basic_block, has_tail=src_k != last
        )
        return _lower_a5_structural_softmax(
            tile_op, source_impl, dtype, rows, last, src_k, repeat_stride,
            config={"is_update": True, "is_data_format_nz": is_nz,
                    "is_basic_block": is_basic_block},
            builder=builder,
        )
    if is_nz or is_basic_block or src_k != last or last > repeat_stride:
        source_impl = _select_a5_no_update_impl(
            flash=flash,
            is_nz=is_nz,
            is_basic_block=is_basic_block,
            has_tail=src_k != last,
            dtype=dtype,
            src_k=src_k,
        )
        return _lower_a5_structural_softmax(
            tile_op, source_impl, dtype, rows, last, src_k, repeat_stride,
            config={"is_flash_v2": flash, "is_update": False,
                    "is_data_format_nz": is_nz, "is_basic_block": is_basic_block},
            builder=builder,
        )
    return _lower_a5_single_nd(
        tile_op,
        src,
        dst,
        sum_tensor,
        max_tensor,
        rows,
        last,
        repeat_stride,
        flash=flash,
        builder=builder,
    )


def _select_a5_no_update_impl(
    *,
    flash: bool,
    is_nz: bool,
    is_basic_block: bool,
    has_tail: bool,
    dtype: DType,
    src_k: int,
) -> str:
    if is_nz:
        prefix = "SoftmaxFlashV2NZ" if flash else "SoftMaxGenericNZ"
        return f"{prefix}{'WithTail' if has_tail else ''}{'NoUpdate' if flash else ''}VFImpl"
    if is_basic_block:
        return "SoftMaxGenericNDVFImpl"
    if src_k == 8 and dtype is DType.FP32:
        return "SingleSoftMaxGenericNDForBlkVFImpl"
    if src_k == 16:
        return "SingleSoftMaxGenericNDAlignedWithBlkVFImpl"
    return "SoftMaxGenericNDWithTailVFImpl" if has_tail else "SoftMaxGenericNDVFImpl"


def _select_a5_update_impl(*, is_nz: bool, is_basic_block: bool, has_tail: bool) -> str:
    if is_nz:
        return f"SoftmaxFlashV2NZ{'WithTail' if has_tail else ''}UpdateVFImpl"
    if is_basic_block:
        return "SoftmaxFlashV2NDUpdateVFImpl"
    return f"SoftmaxFlashV2ND{'WithTail' if has_tail else ''}UpdateVFImpl"


def _lower_a5_structural_softmax(
    tile_op: TileOpEntity,
    source_impl: str,
    dtype: DType,
    rows: int,
    origin_k: int,
    src_k: int,
    repeat_stride: int,
    *,
    config: dict,
    builder=None,
) -> TileOpLatency:
    """Keep a source-selected dav_c310 VF whose leaves exceed simulator coverage."""

    if builder is None:
        builder = VfSegmentBuilder()
    inputs = [tensor_value(item, builder=builder) for item in tile_op.i_operand]
    outputs = [tensor_value(item, builder=builder) for item in tile_op.o_operand]
    repeat = rows * max(1, math.ceil(origin_k / repeat_stride))
    body = [lower_source_instruction(
        tile_op.opcode.value,
        source_impl,
        src=inputs,
        dst=outputs,
        config={"rows": rows, "origin_k": origin_k, "src_k": src_k},
        reason="source_vf_contains_layout_or_reduction_leaves_not_supported_by_vfsimulator",
    )]
    return evaluate_structured_segment(
        tile_op,
        api_name=tile_op.opcode.value,
        source_impl=source_impl,
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=rows * origin_k,
        repeat=repeat,
        repeat_stride=repeat_stride,
        body=body,
        config={**config, "rows": rows, "origin_k": origin_k, "src_k": src_k,
                "structure_only": True},
        builder=builder,
    )


def _lower_a5_single_nd(
    tile_op: TileOpEntity,
    src: TileEntity,
    dst: TileEntity,
    sum_tensor: TileEntity,
    max_tensor: TileEntity,
    rows: int,
    last: int,
    repeat_stride: int,
    *,
    flash: bool,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    dtype = src.data_type_str
    sum_dtype = sum_tensor.data_type_str
    broadcast_stats = not flash or bool(tile_op.attrs.get("output_broadcast", True))
    stats_stride = (16 if sum_dtype is DType.FP16 else 8) if broadcast_stats else 1
    src_mem = indexed_tensor_value(src, f"rows_compute * {last}", builder=builder)
    dst_mem = indexed_tensor_value(dst, f"rows_compute * {last}", builder=builder)
    sum_mem = indexed_tensor_value(sum_tensor, f"rows_compute * {stats_stride}", builder=builder)
    max_mem = indexed_tensor_value(max_tensor, f"rows_compute * {stats_stride}", builder=builder)
    workspace = (tile_op.i_operand[-1] if len(tile_op.i_operand) > 1 else
                 TileEntity(f"{tile_op.magic}:work", DType.UINT8, MemLoc.UB, [rows * (32 + last * 4)]))
    # The first rows*32 bytes are reserved for scalar reduction scratch.
    work = indexed_tensor_value(workspace, f"{rows * 8} + rows_compute * {last}", DType.FP32, builder=builder)
    active = mask_value(DType.FP32, "preg_count", builder=builder)
    full = mask_value(DType.FP32, "preg_full", builder=builder)
    one = mask_value(DType.FP32, "preg_one", builder=builder)
    block = mask_value(DType.FP32, "preg_block", builder=builder)
    broadcast_stats = not flash or bool(tile_op.attrs.get("output_broadcast", True))
    sreg = scalar_value("origin_k", value=last, builder=builder)
    src_reg = reg_value(DType.FP32, "src", builder=builder)
    max_reg = reg_value(DType.FP32, "max", builder=builder)
    sum_reg = reg_value(DType.FP32, "sum", builder=builder)
    tmp_reg = reg_value(DType.FP32, "tmp", builder=builder)
    dst_reg = reg_value(DType.FP32, "dst", builder=builder)
    def store_stat(memory, register):
        if broadcast_stats:
            return [
                lower_reg_duplicate(register, register, block, DType.FP32, source_kind="RegTensor"),
                _store_float(memory, register, block, sum_dtype),
            ]
        return [_store_reduce(memory, register, one, sum_dtype)]

    row_body = [
        _load_float(src_reg, src_mem, active, dtype),
        lower_reg_reduce_max(max_reg, src_reg, active, DType.FP32),
        *store_stat(max_mem, max_reg),
        lower_reg_duplicate(max_reg, max_reg, full, DType.FP32, source_kind="RegTensor"),
        lower_reg_sub(dst_reg, src_reg, max_reg, active, DType.FP32),
        lower_reg_exp(tmp_reg, dst_reg, active, DType.FP32),
        _store_float(dst_mem if flash else work, tmp_reg, active, dtype if flash else DType.FP32),
        lower_reg_reduce_sum(sum_reg, tmp_reg, active, DType.FP32),
        *store_stat(sum_mem, sum_reg),
    ]
    body = [
        lower_reg_update_mask(active, sreg, DType.FP32),
        lower_reg_create_mask(full, DType.FP32),
        (lower_reg_create_mask(block, DType.FP32, pattern="VL16" if sum_dtype is DType.FP16 else "VL8")
         if broadcast_stats else lower_reg_create_mask(one, DType.FP32, pattern="VL1")),
        VfLoopEntity(count=rows, unroll=1, body=row_body, name="rows_compute"),
    ]
    if not flash:
        sum_mem = indexed_tensor_value(sum_tensor, f"rows_normalize * {stats_stride}", builder=builder)
        dst_mem = indexed_tensor_value(dst, f"rows_normalize * {last}", builder=builder)
        work = indexed_tensor_value(workspace, f"{rows * 8} + rows_normalize * {last}", DType.FP32, builder=builder)
        body.append(VfMembarEntity(VfMembarType.VST_VLD))
        normalize_row = [
            _load_float(sum_reg, sum_mem, full, sum_dtype),
            lower_reg_duplicate(sum_reg, sum_reg, full, DType.FP32, source_kind="RegTensor"),
            lower_reg_load_align(tmp_reg, work),
            lower_reg_div(dst_reg, tmp_reg, sum_reg, active, DType.FP32),
            _store_float(dst_mem, dst_reg, active, dtype),
        ]
        body.append(VfLoopEntity(count=rows, unroll=1, body=normalize_row, name="rows_normalize"))
    source_impl = "SingleSoftMaxGenericNDVFImpl"
    return evaluate_structured_segment(
        tile_op,
        api_name=tile_op.opcode.value,
        source_impl=source_impl,
        terminal=VInst.VEXP,
        dtype=dtype,
        count=rows * last,
        repeat=rows,
        repeat_stride=repeat_stride,
        body=body,
        config={"is_flash_v2": flash, "output_broadcast": broadcast_stats,
                "stats_stride": (16 if sum_dtype is DType.FP16 else 8) if broadcast_stats else 1,
                "rows": rows, "last": last},
        builder=builder,
    )


def _lower_a5_flash_update(
    tile_op: TileOpEntity,
    src: TileEntity,
    dst: TileEntity,
    sum_tensor: TileEntity,
    max_tensor: TileEntity,
    rows: int,
    last: int,
    src_k: int,
    repeat_stride: int,
    *,
    builder=None,
) -> TileOpLatency:
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) < 3:
        raise ValueError("A5 SoftmaxFlashV2 update requires src, in_exp_sum, and in_max")
    if len(tile_op.o_operand) < 4:
        raise ValueError("A5 SoftmaxFlashV2 update requires dst, exp_sum, max, and exp_max outputs")
    in_sum, in_max = tile_op.i_operand[1:3]
    exp_max = tile_op.o_operand[3]
    dtype = src.data_type_str
    sum_dtype = sum_tensor.data_type_str
    src_mem, dst_mem = tensor_value(src, builder=builder), tensor_value(dst, builder=builder)
    sum_mem, max_mem = tensor_value(sum_tensor, builder=builder), tensor_value(max_tensor, builder=builder)
    in_sum_mem, in_max_mem, exp_max_mem = tensor_value(in_sum, builder=builder), tensor_value(in_max, builder=builder), tensor_value(exp_max, builder=builder)
    full = mask_value(DType.FP32, "preg_full", builder=builder)
    active = mask_value(DType.FP32, "preg_count", builder=builder)
    one = mask_value(DType.FP32, "preg_one", builder=builder)
    sreg = scalar_value("origin_k", value=last, builder=builder)
    compute_mask = full if last == repeat_stride else active
    src_reg, max_reg = reg_value(DType.FP32, "src", builder=builder), reg_value(DType.FP32, "max", builder=builder)
    old_max, exp_max_reg = reg_value(DType.FP32, "old_max", builder=builder), reg_value(DType.FP32, "exp_max", builder=builder)
    sum_reg, tmp_reg = reg_value(DType.FP32, "sum", builder=builder), reg_value(DType.FP32, "tmp", builder=builder)
    row_body = []
    if compute_mask is active:
        row_body.append(lower_reg_update_mask(active, sreg, DType.FP32))
    row_body.extend([
        _load_float(src_reg, src_mem, compute_mask, dtype),
        lower_reg_reduce_max(max_reg, src_reg, compute_mask, DType.FP32),
        _load_float(old_max, in_max_mem, one, sum_dtype, load_dist="DIST_BRC_B32"),
        lower_reg_max(max_reg, max_reg, old_max, one, DType.FP32),
        _store_reduce(max_mem, max_reg, one, sum_dtype),
        lower_reg_fused_exp_sub(exp_max_reg, old_max, max_reg, one, DType.FP32),
        lower_source_instruction(
            "SoftmaxFlashV2", "StoreExpMax", src=[exp_max_reg, one], dst=[exp_max_mem],
            reason="store_depends_on_vfsimulator_unsupported_fused_exp_sub",
        ),
        lower_reg_duplicate(
            sum_reg, scalar_value("zero", dtype=DType.FP32, value=0.0, builder=builder), full,
            DType.FP32, source_kind="Scalar",
        ),
        lower_reg_duplicate(max_reg, max_reg, compute_mask, DType.FP32, source_kind="RegTensor"),
        lower_reg_fused_exp_sub(tmp_reg, src_reg, max_reg, compute_mask, DType.FP32),
        lower_source_instruction(
            "SoftmaxFlashV2", "StoreExp", src=[tmp_reg, compute_mask], dst=[dst_mem],
            reason="store_depends_on_vfsimulator_unsupported_fused_exp_sub",
        ),
        lower_source_instruction(
            "Reg::ReduceSum", "REDUCE_SUM", src=[tmp_reg, compute_mask], dst=[sum_reg],
            reason="reduce_depends_on_vfsimulator_unsupported_fused_exp_sub",
        ),
        _load_float(tmp_reg, in_sum_mem, one, sum_dtype, load_dist="DIST_BRC_B32"),
        lower_source_instruction(
            "Reg::Mul", "MUL", src=[exp_max_reg, tmp_reg, one], dst=[tmp_reg],
            reason="mul_depends_on_vfsimulator_unsupported_fused_exp_sub",
        ),
        lower_source_instruction(
            "Reg::Add", "ADD", src=[sum_reg, tmp_reg, one], dst=[sum_reg],
            reason="add_depends_on_vfsimulator_unsupported_fused_exp_sub",
        ),
        lower_source_instruction(
            "SoftmaxFlashV2", "StoreExpSum", src=[sum_reg, one], dst=[sum_mem],
            reason="store_depends_on_vfsimulator_unsupported_fused_exp_sub",
        ),
    ])
    body = [
        lower_reg_create_mask(full, DType.FP32),
        lower_reg_create_mask(one, DType.FP32, pattern="VL1"),
        VfLoopEntity(count=rows, unroll=1, body=row_body, name="rows_update"),
    ]
    return evaluate_structured_segment(
        tile_op,
        api_name="SoftmaxFlashV2",
        source_impl=(
            "SoftmaxFlashV2M1NDWithTailUpdateVFImpl"
            if src_k != last else "SoftmaxFlashV2M1NDUpdateVFImpl"
        ),
        terminal=VInst.VEXP,
        dtype=dtype,
        count=rows * last,
        repeat=rows,
        repeat_stride=repeat_stride,
        body=body,
        config={"is_update": True, "rows": rows, "last": last, "src_k": src_k},
        builder=builder,
    )


def _load_float(dst, src, active, dtype, *, load_dist="DIST_NORM"):
    if dtype is DType.FP32:
        return lower_reg_load_align(dst, src, load_dist=load_dist)
    return lower_source_instruction(
        "SoftMax", "LoadIfNeedCast", src=[src, active], dst=[dst],
        reason="helper_combines_distributed_load_and_fp16_to_fp32_cast",
        config={"load_dist": load_dist, "src_dtype": dtype.name},
    )


def _store_float(dst, src, active, dtype):
    if dtype is DType.FP32:
        return lower_reg_store_align(dst, src, active)
    return lower_source_instruction(
        "SoftMax", "StoreIfNeedCast", src=[src, active], dst=[dst],
        reason="helper_combines_fp32_to_fp16_cast_and_distributed_store",
        config={"dst_dtype": dtype.name},
    )


def _store_reduce(dst, src, active, dtype):
    if dtype is DType.FP32:
        return lower_reg_store_align(dst, src, active, store_dist="DIST_FIRST_ELEMENT_B32")
    return lower_source_instruction(
        "SoftMax", "StoreIfNeedCastM1", src=[src, active], dst=[dst],
        reason="helper_combines_fp32_to_fp16_cast_and_first_element_store",
        config={"dst_dtype": dtype.name},
    )


__all__ = ["lower_a2_softmax_like", "lower_a5_softmax"]
