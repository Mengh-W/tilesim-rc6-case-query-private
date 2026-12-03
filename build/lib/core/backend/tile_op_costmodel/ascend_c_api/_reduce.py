# Copyright (c) Huawei Technologies Co., Ltd. 2026-2026. All rights reserved.
"""提供当前模块的相关实现。"""

from core.arch.names import ArchFamily
from core.backend.tile_op_costmodel.ascend_c_api._common import lower_child, require_dtype
from core.backend.tile_op_costmodel.ascend_c_api.cce_costmodel import evaluate_cce_latency
from core.backend.tile_op_costmodel.entity import CceInst, TileOpEntity, TileOpLatency
from core.common.tile_op_enum import TileOpCode
from core.common.vinst import VInst

from core.common.entity import DType
from core.backend.vf_costmodel.entity import VfLoopEntity
from .reg_api.continuous import (
    evaluate_structured_segment, mask_value, reg_value, scalar_value,
    require_matching_ub_operands, tensor_value,
)
from .reg_api.load_align import lower_reg_load_align_data_block
from .reg_api.update_mask import lower_reg_update_mask
from .reg_api.reduce_sum_with_data_block import lower_reg_reduce_sum_with_data_block
from .reg_api.store_un_align import lower_reg_store_un_align
from .reg_api.store_un_align_post import lower_reg_store_un_align_post

from .reg_api.reduce_max_with_data_block import lower_reg_reduce_max_with_data_block
from .reg_api.reduce_min_with_data_block import lower_reg_reduce_min_with_data_block
from .reg_api.reduce_sum import lower_reg_reduce_sum
from .reg_api.reduce_max import lower_reg_reduce_max
from .reg_api.reduce_min import lower_reg_reduce_min
from .reg_api.de_interleave import lower_reg_de_interleave
from .reg_api.interleave import lower_reg_interleave
from .reg_api.duplicate import lower_reg_duplicate
from core.backend.tile_op_costmodel.ascend_c_api.reg_api._segment import VfSegmentBuilder


def lower_fixed_reduce(tile_op: TileOpEntity, inst: VInst, *, builder=None) -> TileOpLatency:
    """下沉fixed reduce相关内容。"""
    if builder is None:
        builder = VfSegmentBuilder()
    if getattr(tile_op.context.arc_config, "arch_family", ArchFamily.A2_A3) is ArchFamily.A5:
        return _lower_a5_fixed_reduce(tile_op, builder=builder)
    dtype = require_dtype(tile_op, {DType.FP16, DType.FP32})
    repeat = tile_op.attrs.get("repeat_time", 1)
    if not isinstance(repeat, int) or not 0 <= repeat <= 255:
        raise ValueError(f"{tile_op.opcode.value} repeat_time must be an int in [0, 255]")

    cce_list = []
    if tile_op.attrs.get("is_set_mask", True):
        mask = tile_op.attrs.get("mask")
        if mask is None:
            mask = 256 // dtype.size
        if isinstance(mask, int):
            mask_attrs = {"len": mask, "dtype": dtype}
        elif isinstance(mask, (list, tuple)) and len(mask) == 2:
            mask_attrs = {"cce_args": [mask[1], mask[0]]}
        else:
            raise TypeError(f"{tile_op.opcode.value} mask must be int or a two-item sequence")
        cce_list.extend(lower_child(tile_op, TileOpCode.SET_MASK, attrs=mask_attrs).cce_list)

    cce_list.append(CceInst(
        inst,
        dtype=dtype,
        repeat=repeat,
        args={
            "dstRepeatStride": tile_op.attrs.get("dst_repeat_stride", 1),
            "srcBlockStride": tile_op.attrs.get("src_block_stride", 1),
            "srcRepeatStride": tile_op.attrs.get("src_repeat_stride", 8),
            "order": tile_op.attrs.get("order", "ORDER_VALUE_INDEX"),
        },
    ))
    return evaluate_cce_latency(tile_op, cce_list)


def _lower_a5_fixed_reduce(tile_op: TileOpEntity, *, builder=None) -> TileOpLatency:
    """CANN 9.1 dav_3510 ReduceUnalignCall, normal contiguous-mask branch.

    Mask production is outside the repeat loop. Store alignment state and both
    post-update addresses are loop-carried, including the final store flush.
    Individual unsupported leaves remain visible; they cannot yield timing.
    """
    if builder is None:
        builder = VfSegmentBuilder()
    if len(tile_op.i_operand) != 1 or len(tile_op.o_operand) != 1:
        raise ValueError("A5 fixed reduction requires one input and one output")
    src, dst = tile_op.i_operand[0], tile_op.o_operand[0]
    dtype = src.data_type_str
    if dtype not in {DType.FP16, DType.FP32}:
        raise NotImplementedError("A5 fixed reduction supports FP16/FP32")
    require_matching_ub_operands([src, dst], dtype, "fixed reduction")
    spec = {
        TileOpCode.BLOCK_REDUCE_SUM: ("BlockReduceSum", lower_reg_reduce_sum_with_data_block, VInst.VCGADD, 8),
        TileOpCode.BLOCK_REDUCE_MAX: ("BlockReduceMax", lower_reg_reduce_max_with_data_block, VInst.VCGMAX, 8),
        TileOpCode.BLOCK_REDUCE_MIN: ("BlockReduceMin", lower_reg_reduce_min_with_data_block, VInst.VCGMIN, 8),
        TileOpCode.WHOLE_REDUCE_SUM: ("WholeReduceSum", lower_reg_reduce_sum, VInst.VCADD, 1),
        TileOpCode.WHOLE_REDUCE_MAX: ("WholeReduceMax", lower_reg_reduce_max, VInst.VCMAX, 1),
        TileOpCode.WHOLE_REDUCE_MIN: ("WholeReduceMin", lower_reg_reduce_min, VInst.VCMIN, 1),
    }
    api_name, reducer, terminal, output_count = spec[tile_op.opcode]
    ordered = tile_op.opcode in {TileOpCode.WHOLE_REDUCE_MAX, TileOpCode.WHOLE_REDUCE_MIN}
    order = tile_op.attrs.get("order", "ORDER_VALUE_INDEX")
    if ordered:
        if order not in {"ORDER_VALUE_INDEX", "ORDER_INDEX_VALUE", "ORDER_ONLY_VALUE", "ORDER_ONLY_INDEX"}:
            raise ValueError("A5 WholeReduceMax/Min has invalid order")
        if order in {"ORDER_VALUE_INDEX", "ORDER_INDEX_VALUE"} or (dtype.size == 2 and order == "ORDER_ONLY_INDEX"):
            output_count = 2
    attrs = tile_op.attrs
    if (attrs.get("mask_mode", "normal") != "normal"
            or attrs.get("is_counter_mode", False) or attrs.get("counter_mode", False)
            or attrs.get("is_set_mask", True) is not True):
        raise NotImplementedError("A5 fixed reduction requires normal mask mode and is_set_mask=True")
    if attrs.get("overload", "mask") != "mask":
        raise NotImplementedError("A5 fixed reduction requires the mask/repeat overload")
    vl = 256 // dtype.size
    mask_count = attrs.get("mask", vl)
    if isinstance(mask_count, (list, tuple)):
        raise NotImplementedError("A5 fixed reduction bitmask/MoveMask branch is not expanded")
    if type(mask_count) is not int or not 1 <= mask_count <= vl:
        raise ValueError(f"A5 fixed reduction mask must be in [1, {vl}]")
    repeat = attrs.get("repeat_time", 1)
    if type(repeat) is not int or not 0 <= repeat <= 255:
        raise ValueError("A5 fixed reduction repeat_time must be in [0, 255]")
    if repeat == 0:
        raise NotImplementedError("A5 fixed reduction zero-repeat VF setup is not modeled")
    dst_stride = attrs.get("dst_repeat_stride", 1)
    block_stride = attrs.get("src_block_stride", 1)
    src_stride = attrs.get("src_repeat_stride", 8)
    if any(type(x) is not int or not 0 <= x <= 65535
           for x in (dst_stride, block_stride, src_stride)):
        raise ValueError("A5 fixed reduction strides must be uint16")

    # With dst stride zero, the SDK loads only the last input repeat.
    loop_count = 1 if dst_stride == 0 else repeat
    src_offset_bytes = (repeat - 1) * src_stride * 32 if dst_stride == 0 else 0
    source, target = tensor_value(src, dtype, "src", builder=builder), tensor_value(dst, dtype, "dst", builder=builder)
    src_address = scalar_value("src_address_offset_bytes", dtype=DType.UINT64, value=src_offset_bytes, builder=builder)
    dst_address = scalar_value("dst_address_offset_bytes", dtype=DType.UINT64, value=0, builder=builder)
    predicate = mask_value(dtype, builder=builder)
    remaining = scalar_value("mask_count", value=mask_count, builder=builder)
    loaded, reduced = reg_value(dtype, "loaded", builder=builder), reg_value(dtype, "reduced", builder=builder)
    align = reg_value(DType.UINT8, "store_alignment", reg_kind="UnalignReg", builder=builder)
    align = builder.update_operand(align, shape=tuple([32]))
    load = lower_reg_load_align_data_block(
        loaded, source, src_address, predicate, block_stride=block_stride, repeat_stride=src_stride,
    )
    store = lower_reg_store_un_align(target, reduced, align, dtype, post_update_stride=output_count)
    post_stride = 0 if dst_stride <= 1 else output_count * (dst_stride - 1)
    flush = lower_reg_store_un_align_post(target, align, dtype, post_update_stride=post_stride)
    # llvm.hivm.vstas.post consumes UST and returns only the updated pointer.
    for node, stride in ((store, output_count), (flush, post_stride)):
        node.src.append(dst_address.value_id)
        node.dst.append(dst_address.value_id)
        node.attrs.update(reason="tilesim_unaligned_store_state_adapter_not_implemented",
                           post_update_bytes=stride * dtype.size, address_base="dst")
    reduction = [reducer(reduced, loaded, predicate, dtype)]
    if ordered and order in {"ORDER_INDEX_VALUE", "ORDER_ONLY_INDEX"}:
        zeros = reg_value(dtype, "zeros", builder=builder)
        even, odd, unused = (reg_value(dtype, name, builder=builder) for name in ("even", "odd", "unused"))
        reduction.extend([
            lower_reg_duplicate(zeros, scalar_value("zero", dtype=dtype, value=0, builder=builder), predicate, dtype, source_kind="scalar"),
            lower_reg_de_interleave(even, odd, reduced, zeros, dtype),
            lower_reg_interleave(reduced, unused, odd, even, dtype),
        ])
        if dtype.size == 2 and order == "ORDER_ONLY_INDEX":
            reduction.append(lower_reg_interleave(reduced, unused, reduced, zeros, dtype))
    loop_body = [load, *reduction, store]
    if dst_stride != 1:
        loop_body.append(flush)
    body = [lower_reg_update_mask(predicate, remaining, dtype),
            VfLoopEntity(count=loop_count, body=loop_body, name="block_reduce_repeat")]
    if dst_stride == 1:
        body.append(flush)
    if tile_op.context.evaluate_cce:
        raise NotImplementedError(
            f"A5 {api_name} is expanded, but VFSim lacks required predicate/load/reduce leaves and "
            "TileSim lacks the VSTUS/VSTAS state adapter; no valid cycle prediction"
        )
    result = evaluate_structured_segment(
        tile_op, api_name=api_name, source_impl=f"{api_name}Impl/" + ("WholeReduceUnalignCall" if ordered else "ReduceUnalignCall"),
        terminal=terminal, dtype=dtype, count=loop_count * vl, repeat=loop_count,
        repeat_stride=vl, body=body,
        config={"overload": "mask", "mask_mode": "normal", "mask": mask_count,
                "src_dtype": dtype.name, "dst_dtype": dtype.name, "requested_repeat": repeat,
                "src_offset_bytes": src_offset_bytes, "outputs_per_repeat": output_count, "order": order if ordered else None,
                "src_block_stride": block_stride, "src_repeat_stride": src_stride,
                "dst_repeat_stride": dst_stride, "structure_only": True,
                "alignment_initialization": "llvm.hivm.init.vector.align.data",
                "alignment_state": "store_alignment", "alignment_state_bytes": 32},
        builder=builder,
    )
    from ._scalar import scalar
    from ._state import memory_operand
    outside = []
    if ordered:
        # PopStackBuffer<LCM>: use TPipe.bufPool[1] and the SDK's UB stack top.
        stack = f"{tile_op.magic}:stack"
        pipe = f"{tile_op.magic}:pipe"
        outside.extend([scalar("LOAD", pipe, "g_vecTPipePtr"),
                        scalar("LOAD", stack, pipe, byte_offset=108, bytes=4),
                        scalar("SUB", stack, 253952, stack)])
        parity = 124 if tile_op.opcode is TileOpCode.WHOLE_REDUCE_MAX else 123
        words = [(parity << 48) | (111 << 32) | (1 << 16) | repeat,
                 {"op": "ADDRESS", "operand": memory_operand(src, builder=builder)},
                 (src_stride << 32) | block_stride, mask_count]
        outside.extend(CceInst(VInst.SCALAR_UB_STORE, dtype=DType.UINT64,
            args={"src": word, "dst": stack, "byte_offset": i * 8, "bytes": 8})
            for i, word in enumerate(words))
    control, mode = f"{tile_op.magic}:ctrl", f"{tile_op.magic}:normal_mask"
    outside.extend([CceInst(VInst.GET_CTRL, args={"src": "CTRL", "dst": control}),
                    scalar("AND", mode, control, 1 << 56),
                    scalar("CMP_EQ", mode, mode, 0)])
    # This handler's existing support contract requires normal mask mode.
    # Preserve the compiler's conditional call and its state producer even
    # though the counter-mode branch is outside that contract.
    result.cce_list[0].args.update(execution_condition=mode,
        required_input_state={"CTRL[56]": 0})
    result.cce_list = [*outside, *result.cce_list]
    result.metadata["required_input_state"] = {"CTRL[56]": 0}
    return result



__all__ = ["lower_fixed_reduce"]
