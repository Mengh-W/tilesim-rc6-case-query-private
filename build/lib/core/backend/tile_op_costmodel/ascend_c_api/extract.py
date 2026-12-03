# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from dataclasses import replace
from math import prod

from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, resolve_symbolic_int
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.ascend_c_api.reg_api import (
    evaluate_structured_segment,
    lower_reg_create_mask,
    lower_reg_de_interleave,
    lower_reg_load_align,
    lower_reg_store_align,
    mask_value,
    reg_value,
    require_ub_operands,
    tensor_value,
)
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._instruction import (
    lower_source_instruction,
)
from .reg_api.squeeze import lower_reg_squeeze_packed_fp16
from core.backend.tile_op_costmodel.entity import TileEntity, TileOpEntity, TileOpLatency
from core.backend.tile_op_costmodel.tile_op_registry import tile_op_dispatch_cce, tile_op_handler
from core.arch.names import ArchFamily
from core.common.entity import DType
from core.common.tile_op_enum import TileOpCode, TileOpType
from core.common.vinst import CcePipe
from core.common.vinst import VInst
from core.backend.vf_costmodel.entity import VfLoopEntity
from core.backend.vf_costmodel.entity import VfValueEntity
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder

_DEFAULT_REPEAT_STRIDE = 8


@tile_op_handler(TileOpCode.EXTRACT, TileOpType.ASCEND_C_API, version=1, arch=[ArchFamily.A2_A3, ArchFamily.A5])
def ascend_c_api_extract(tile_op: TileOpEntity) -> TileOpLatency:
    builder = VfSegmentBuilder()
    if not tile_op.i_operand or len(tile_op.o_operand) < 2:
        raise ValueError("Extract requires one sorted input and dst_value/dst_index outputs")
    sorted_tensor = tile_op.i_operand[0]
    dtype = sorted_tensor.data_type_str
    if not isinstance(dtype, DType) or dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("dav_c220 Extract supports half / float sorted values")

    repeat = tile_op.attrs.get("repeat_time")
    if repeat is None:
        raise ValueError("Extract requires attrs['repeat_time'] (BASE_TOPK / 32 in the caller)")
    repeat = resolve_symbolic_int(repeat, tile_op.attrs, "Extract repeat_time", lo=0, hi=255)

    if tile_op.context.arc_config.arch_family is ArchFamily.A5:
        return _lower_a5_extract(tile_op, repeat, builder=builder)

    dst_value = tile_op.o_operand[0]
    dst_index = tile_op.o_operand[1]

    cce_list = []
    value_pattern = 3 if dtype is DType.FP16 else 1
    cce_list.extend(_gather_mask(tile_op, sorted_tensor, dst_value, value_pattern, repeat).cce_list)
    cce_list.extend(_pipe_barrier(tile_op).cce_list)
    cce_list.extend(_gather_mask(tile_op, sorted_tensor, dst_index, 2, repeat * 2).cce_list)
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_extract(tile_op: TileOpEntity, repeat: int, *, builder=None) -> TileOpLatency:
    """Lower the dav_c310 ``ExtractVf`` pair loop and optional tail."""

    if builder is None:
        builder = VfSegmentBuilder()
    sorted_tensor = tile_op.i_operand[0]
    dst_value, dst_index = tile_op.o_operand[:2]
    dtype = sorted_tensor.data_type_str
    if dst_value.data_type_str is not dtype:
        raise ValueError("A5 Extract sorted and value output dtypes must match")
    if dst_index.data_type_str is not DType.INT32:
        raise ValueError("A5 Extract index output must use INT32 as TileSim's uint32 representation")
    require_ub_operands([sorted_tensor, dst_value, dst_index], "Extract")

    if tile_op.context.evaluate_cce:
        raise NotImplementedError("A5 Extract distributed two-register load/deinterleave/squeeze is incomplete in VFSim")
    sorted_mem = tensor_value(sorted_tensor, dtype, "sorted", builder=builder)
    dst_value_mem = tensor_value(dst_value, dtype, "dst_value", builder=builder)
    dst_index_mem = tensor_value(dst_index, DType.INT32, "dst_index", builder=builder)
    body = _a5_extract_fp32_body(
        sorted_mem, dst_value_mem, dst_index_mem, repeat
    ,    builder=builder,
    ) if dtype is DType.FP32 else _a5_extract_fp16_body(
        sorted_mem, dst_value_mem, dst_index_mem, repeat
    ,    builder=builder,
    )
    return evaluate_structured_segment(
        tile_op,
        api_name="Extract",
        source_impl="ExtractVf",
        terminal=VInst.VPLACEHOLDER,
        dtype=dtype,
        count=repeat * 32,
        repeat=repeat,
        repeat_stride=32,
        body=body,
        config={
            "overload": "value_index",
            "pair_loops": repeat // 2,
            "tail": repeat % 2,
            "structure_only": True,
        },
        builder=builder,
    )


def _a5_extract_fp32_body(sorted_mem, dst_value_mem, dst_index_mem, repeat: int, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    value_reg = reg_value(DType.FP32, "value_reg", builder=builder)
    index_reg = reg_value(DType.FP32, "index_reg", builder=builder)
    mask = mask_value(DType.FP32, builder=builder)
    body = [lower_reg_create_mask(mask, DType.FP32)]
    pair_loop = repeat // 2
    if pair_loop:
        body.append(
            VfLoopEntity(
                count=pair_loop,
                unroll=1,
                name="ExtractVf_pairs",
                body=[
                    _load_deinterleaved_pair(_extract_view(sorted_mem, "ExtractVf_pairs * 128", "pair_input", width=128, builder=builder), value_reg, index_reg),
                    lower_reg_store_align(_extract_view(dst_value_mem, "ExtractVf_pairs * 64", "pair_values", builder=builder), value_reg, mask),
                    lower_reg_store_align(_extract_view(dst_index_mem, "ExtractVf_pairs * 64", "pair_indices", builder=builder), index_reg, mask),
                ],
            )
        )
    if repeat % 2:
        body.extend(
            _extract_tail_loads(_extract_view(sorted_mem, (repeat // 2) * 128, "tail_input", builder=builder), value_reg, index_reg, DType.FP32, builder=builder)
        )
        half_mask = mask_value(DType.FP32, "tail_half_mask", builder=builder)
        body.extend(
            [
                lower_reg_create_mask(half_mask, DType.FP32, pattern="H"),
                lower_reg_store_align(_extract_view(dst_value_mem, (repeat // 2) * 64, "tail_values", builder=builder), value_reg, half_mask),
                lower_reg_store_align(_extract_view(dst_index_mem, (repeat // 2) * 64, "tail_indices", builder=builder), index_reg, half_mask),
            ]
        )
    return body


def _a5_extract_fp16_body(sorted_mem, dst_value_mem, dst_index_mem, repeat: int, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    sorted_mem = builder.operand(replace(sorted_mem, value_id=sorted_mem.value_id, dtype=DType.FP32.desc.lower(), shape=tuple([prod(sorted_mem.shape) // 2])), byte_base=builder.byte_base(sorted_mem))
    packed_value = reg_value(DType.FP32, "packed_value", builder=builder)
    index_reg = reg_value(DType.FP32, "index_reg", builder=builder)
    value_reg = reg_value(DType.FP16, "value_reg", builder=builder)
    index_mask = mask_value(DType.FP32, "index_mask", builder=builder)
    value_mask = mask_value(DType.FP16, "value_half_mask", builder=builder)
    body = [
        lower_reg_create_mask(index_mask, DType.FP32),
        lower_reg_create_mask(value_mask, DType.FP16, pattern="H"),
    ]
    pair_loop = repeat // 2
    if pair_loop:
        body.append(
            VfLoopEntity(
                count=pair_loop,
                unroll=1,
                name="ExtractVf_pairs",
                body=[
                    _load_deinterleaved_pair(_extract_view(sorted_mem, "ExtractVf_pairs * 128", "pair_input", width=128, builder=builder), packed_value, index_reg),
                    lower_reg_squeeze_packed_fp16(value_reg, packed_value, index_mask),
                    lower_reg_store_align(_extract_view(dst_value_mem, "ExtractVf_pairs * 64", "pair_values", builder=builder), value_reg, value_mask),
                    lower_reg_store_align(_extract_view(dst_index_mem, "ExtractVf_pairs * 64", "pair_indices", builder=builder), index_reg, index_mask),
                ],
            )
        )
    if repeat % 2:
        body.extend(
            _extract_tail_loads(_extract_view(sorted_mem, (repeat // 2) * 128, "tail_input", builder=builder), packed_value, index_reg, DType.FP32, builder=builder)
        )
        body.append(lower_reg_squeeze_packed_fp16(value_reg, packed_value, index_mask))
        quarter_mask = mask_value(DType.FP16, "tail_quarter_mask", builder=builder)
        index_half_mask = mask_value(DType.FP32, "tail_index_half_mask", builder=builder)
        body.extend(
            [
                lower_source_instruction(
                    "Reg::CreateMask", "PSET_B16_Q", dst=[quarter_mask],
                    config={"mask_pattern": "Q"},
                    reason="predicate_instruction_not_supported_by_vfsimulator",
                ),
                lower_reg_store_align(_extract_view(dst_value_mem, (repeat // 2) * 64, "tail_values", builder=builder), value_reg, quarter_mask),
                lower_reg_create_mask(index_half_mask, DType.FP32, pattern="H"),
                lower_reg_store_align(_extract_view(dst_index_mem, (repeat // 2) * 64, "tail_indices", builder=builder), index_reg, index_half_mask),
            ]
        )
    return body


def _load_deinterleaved_pair(src, value_reg, index_reg):
    return lower_source_instruction(
        "Reg::LoadAlign",
        "VLDS_DIST_DINTLV_B32",
        src=[src],
        dst=[value_reg, index_reg],
        config={"load_dist": "DIST_DINTLV_B32"},
        reason="two_register_distributed_load_not_supported_by_vfsimulator",
    )


def _extract_tail_loads(src, value_reg, index_reg, dtype: DType, *, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    raw_value = reg_value(dtype, "tail_raw_value", builder=builder)
    return [
        lower_reg_load_align(raw_value, src),
        lower_reg_de_interleave(value_reg, index_reg, raw_value, raw_value, dtype),
    ]


def _gather_mask(
    tile_op: TileOpEntity,
    src: TileEntity,
    dst: TileEntity,
    src1_pattern: int,
    repeat_time: int,
) -> TileOpLatency:
    """处理 `_gather_mask` 的职责。"""
    child = TileOpEntity(
        magic=f"{tile_op.magic}:GatherMask",
        opcode=TileOpCode.GATHER_MASK,
        i_operand=[src],
        o_operand=[dst],
        context=tile_op.context,
        attrs={
            "src1_pattern": src1_pattern,
            "reduce_mode": False,
            "mask": 0,
            "repeat_time": repeat_time,
            "src0_block_stride": 1,
            "src0_repeat_stride": _DEFAULT_REPEAT_STRIDE,
            "src1_repeat_stride": 0,
        },
    )
    return tile_op_dispatch_cce(child, TileOpType.ASCEND_C_API, version=1)


def _pipe_barrier(tile_op: TileOpEntity) -> TileOpLatency:
    """处理 `_pipe_barrier` 的职责。"""
    return lower_child(tile_op, TileOpCode.PIPE_BARRIER, attrs={"pipe": CcePipe.PIPE_V})


__all__ = ["ascend_c_api_extract"]


def _extract_view(memory, offset, name, *, width=64, builder=None):
    if builder is None:
        builder = VfSegmentBuilder()
    return builder.operand(replace(memory, value_id=name, shape=tuple([width]), offsets=tuple([offset])), byte_base=builder.byte_base(memory))
